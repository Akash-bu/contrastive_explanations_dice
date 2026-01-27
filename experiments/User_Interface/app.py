from flask import Flask, render_template, request, jsonify, send_from_directory
import subprocess, json, os, logging, threading, time, hashlib
from datetime import datetime

from experiments.User_Interface.graph_representation import generate_graphs
from inference_lora import generate_explanation_from_reasoner_output
# from chat_server import generate_reply

logging.basicConfig(level=logging.INFO)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
print(f"BASE_DIR: {BASE_DIR}")

app = Flask(__name__,
            static_folder=os.path.join(BASE_DIR, 'static'),
            template_folder=os.path.join(BASE_DIR, 'templates'))

app.config['UPLOAD_FOLDER'] = os.path.join(BASE_DIR, 'uploads')
app.config['OUTPUT_FOLDER'] = os.path.join(BASE_DIR, 'outputs')

EXPLANATION_STORE = {}
EXPLANATION_LOCK = threading.Lock()
EXPLANATION_TIMEOUT_SEC = int(os.getenv("LLAMA_EXPLANATION_TIMEOUT", "45"))
LATEST_REASONER_OUTPUT = None
LATEST_EXPLANATION_ID = None
CHAT_HISTORY = []
CHAT_LOCK = threading.Lock()


def _store_explanation(explanation_id, status, explanation=None, error=None, fallback=None):
    with EXPLANATION_LOCK:
        EXPLANATION_STORE[explanation_id] = {
            "status": status,
            "explanation": explanation,
            "error": error,
            "fallback": fallback,
            "updated_at": time.time(),
        }


def _build_fallback_explanation(reasoner_output):
    experiment = None
    result = None
    if isinstance(reasoner_output, list):
        for exp in reasoner_output:
            if not isinstance(exp, dict):
                continue
            results = exp.get("results")
            if isinstance(results, list) and results:
                experiment = exp
                result = results[0]
                break
    elif isinstance(reasoner_output, dict):
        results = reasoner_output.get("results")
        if isinstance(results, list) and results:
            experiment = reasoner_output
            result = results[0]

    if not experiment or not result:
        return None

    fact = result.get("fact")
    foil = result.get("foil")
    common = result.get("common")
    different = result.get("different")
    conflicts = result.get("conflicts")
    class_expression = experiment.get("class_expression")

    return (
        "Baseline explanation (LLM pending):\n"
        f"- Class expression: {class_expression}\n"
        f"- Fact: {fact}\n"
        f"- Foil: {foil}\n"
        f"- Common evidence: {common}\n"
        f"- Differences: {different}\n"
        f"- Conflicts: {conflicts}"
    )

def _file_sha256(path):
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha.update(chunk)
    return sha.hexdigest()

def _cleanup_duplicate_owl(uploads_dir, current_path, current_hash):
    for name in os.listdir(uploads_dir):
        if not name.endswith(".owl"):
            continue
        candidate_path = os.path.join(uploads_dir, name)
        if os.path.abspath(candidate_path) == os.path.abspath(current_path):
            continue
        try:
            if _file_sha256(candidate_path) == current_hash:
                os.remove(candidate_path)
                logging.info("Removed duplicate OWL file: %s", candidate_path)
        except Exception as exc:
            logging.warning("Failed to check/remove OWL file %s: %s", candidate_path, exc)


def _generate_explanation_async(explanation_id, reasoner_output):
    _store_explanation(
        explanation_id,
        "running",
        fallback=_build_fallback_explanation(reasoner_output),
    )
    start_time = time.time()
    try:
        explanation = generate_explanation_from_reasoner_output(reasoner_output)
        _store_explanation(explanation_id, "ready", explanation=explanation)
        logging.info("LLM explanation generated in %.1fs", time.time() - start_time)
    except Exception as exc:
        logging.exception("LLM explanation generation failed: %s", exc)
        _store_explanation(explanation_id, "error", error="LLM explanation unavailable.")

def _get_latest_explanation_context():
    if not LATEST_EXPLANATION_ID:
        return None
    with EXPLANATION_LOCK:
        data = EXPLANATION_STORE.get(LATEST_EXPLANATION_ID)
    if not data:
        return None
    if data.get("status") == "ready" and data.get("explanation"):
        return data["explanation"]
    fallback = data.get("fallback")
    if fallback:
        return fallback
    return None

def _ensure_explanation_system_message(explanation_context):
    if not explanation_context:
        return
    prefix = "GENERATED EXPLANATION CONTEXT:\n"
    content = f"{prefix}{explanation_context}"
    for idx, entry in enumerate(CHAT_HISTORY):
        if entry.get("role") == "system" and entry.get("content", "").startswith(prefix):
            CHAT_HISTORY[idx]["content"] = content
            return
    CHAT_HISTORY.insert(0, {"role": "system", "content": content}) #model_max_length= 131072 (128 * 1024)

def _history_has_input_json():
    for entry in CHAT_HISTORY:
        if entry.get("role") != "user":
            continue
        if "INPUT JSON:" in entry.get("content", ""):
            return True
    return False

def _validate_and_run_reasoner():
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    reasoner = request.form.get('reasoner')
    file = request.files.get('owl_file')
    json_file = request.files.get('json_file')
    class_expression = request.form.get('class_expression')
    facts = request.form.get('facts')
    foils = request.form.get('foils')

    # Validate that OWL file and reasoner are provided
    if not file or not file.filename.endswith('.owl'):
        return jsonify({
            "error": "OWL file is required.",
            "reasoner_output": {"error": "OWL file is required"}
        })

    if not reasoner:
        return jsonify({
            "error": "Reasoner selection is required.",
            "reasoner_output": {"error": "Reasoner selection is required"}
        })

    filename, ext = os.path.splitext(file.filename)
    owl_file = f"{filename}_{timestamp}{ext}"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], owl_file)
    file.save(filepath)
    owl_hash_full = _file_sha256(filepath)
    owl_hash = owl_hash_full[:12]
    _cleanup_duplicate_owl(app.config['UPLOAD_FOLDER'], filepath, owl_hash_full)

    output_filename = f"reasoner_output_{timestamp}"
    output_file_path = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)

    # --- CASE 1: User uploaded a JSON file (should only contain experiments section (tooltip already designed for reference)) ---
    if json_file and json_file.filename.endswith('.json'):
        temp_json_filename = f"temp_{os.path.splitext(json_file.filename)[0]}_{timestamp}.json"
        temp_json_path = os.path.join(app.config['UPLOAD_FOLDER'], temp_json_filename)
        json_file.save(temp_json_path)  # temporary json file is saved in the uploads folder

        with open(temp_json_path, "r") as f:
            uploaded_json = json.load(f)

        if "experiments" not in uploaded_json:
            os.remove(temp_json_path)  # temporary json file is removed from the uploads folder
            return jsonify({
                "error": "JSON file must contain an 'experiments' field.",
                "reasoner_output": {"error": "Missing 'experiments' field in JSON"}
            })

        experiments = uploaded_json["experiments"]
        if not isinstance(experiments, list) or len(experiments) == 0:
            os.remove(temp_json_path)  # temporary json file is removed
            return jsonify({
                "error": "JSON file must contain a non-empty 'experiments' array.",
                "reasoner_output": {"error": "Invalid or empty 'experiments' array in JSON"}
            })

        # Clean up temp file
        os.remove(temp_json_path)

    # --- CASE 2: User entered the details manually ---
    else:
        if not class_expression or not facts or not foils:
            return jsonify({
                "error": "Please provide class expression, facts, and foils when not uploading a JSON file.",
                "reasoner_output": {"error": "Missing required fields for manual entry"}
            })

        experiments = [
            {
                "class_expression": class_expression,
                "facts": [f.strip() for f in facts.split(",") if f.strip()],
                "foils": [f.strip() for f in foils.split(",") if f.strip()]
            }
        ]

    input_json = {
        "ontology_input_file_path": filepath,
        "output_file_path": output_file_path,
        "reasoner": reasoner.upper(),
        "output_format": "json",
        "experiments": experiments
    }

    signature_payload = {
        "owl_sha256": owl_hash,
        "reasoner": reasoner.upper(),
        "output_format": "json",
        "experiments": experiments,
    }
    signature = hashlib.sha256(
        json.dumps(signature_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:12]
    input_json_filename = f"input_json_{signature}.json"
    input_json_path = os.path.join(app.config['UPLOAD_FOLDER'], input_json_filename)

    with open(input_json_path, "w") as f:
        json.dump(input_json, f, indent=2)

    logging.info(f"Created input JSON: {input_json_path}")
    logging.info(f"OWL file: {filepath}")
    logging.info(f"Reasoner: {reasoner}")
    logging.info(f"Number of experiments: {len(experiments)}")
    logging.info(f"Output will be saved to: {output_file_path}.json")

    # --- Build Java command and run the subprocesss---
    project_root = os.path.dirname(os.path.dirname(BASE_DIR))
    # Old classpath:
    # classpath = (
    #     os.path.join(project_root, "target", "classes")
    #     + ":"
    #     + os.path.join(project_root, "target", "contrastive-explanations-0.3-SNAPSHOT-jar-with-dependencies.jar")
    # )
    classpath = os.path.join(
        project_root, "experiments", "contrastive-explanations-reasoner.jar"
    )

    command = [
        "java",
        "-cp", classpath,
        "anonymized.contrastive.experiments.FactFoilFileWriter",
        input_json_path
    ]
    logging.info(f"Running Java CMD: {' '.join(command)}")

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=True,
            cwd=project_root
        )
        logging.info("Java subprocess executed successfully")
        # logging.info(f"Java STDOUT:\n{result.stdout}")
        # logging.info(f"Java STDERR:\n{result.stderr}")

        # --- Handle reasoner output file ---
        # Java appends .json to the output_file_path, so the file will be at output_file_path + ".json"
        expected_output = output_file_path + ".json"
        timestamped_output = os.path.join(app.config['OUTPUT_FOLDER'], f"reasoner_output_{timestamp}.json") #file will be saved in the output folder

        output_file_found = None
        if os.path.exists(expected_output):
            if expected_output != timestamped_output:
                if os.path.exists(timestamped_output):
                    # Remove old file if it exists
                    os.remove(timestamped_output)
                os.rename(expected_output, timestamped_output)
                logging.info(f"Output file moved to {timestamped_output}")
                output_file_found = timestamped_output
            else:
                logging.info(f"Output file found at {timestamped_output}")
                output_file_found = timestamped_output
        else:
            logging.warning(f"Expected output file not found at {expected_output}")
            # Try to find any JSON file in the outputs folder as fallback
            if os.path.exists(app.config['OUTPUT_FOLDER']):
                output_files = [f for f in os.listdir(app.config['OUTPUT_FOLDER']) if f.endswith('.json')]
                if output_files:
                    latest_file = max(output_files, key=lambda f: os.path.getmtime(os.path.join(app.config['OUTPUT_FOLDER'], f)))
                    timestamped_output = os.path.join(app.config['OUTPUT_FOLDER'], latest_file)
                    logging.info(f"Using latest output file found: {timestamped_output}")
                    output_file_found = timestamped_output

        # Load JSON results if file exists
        reasoner_output = None
        if output_file_found and os.path.exists(output_file_found):
            try:
                with open(output_file_found, "r") as f:
                    reasoner_output = json.load(f)
                    logging.info(f"Successfully loaded JSON output from {output_file_found}")
            except json.JSONDecodeError as e:
                logging.error(f"Error reading reasoner output JSON: {e}")
                reasoner_output = {"error": f"Could not decode JSON output: {str(e)}"}
            except Exception as e:
                logging.error(f"Unexpected error reading output file: {e}")
                reasoner_output = {"error": f"Error reading output file: {str(e)}"}
        else:
            logging.warning("No output file found after Java execution")
            reasoner_output = {"error": "Output file not found. Check Java stdout/stderr for details."}
        return reasoner_output, output_file_found, timestamp, result, input_json_path
    except subprocess.CalledProcessError as e:
        return jsonify({
            "error": "Java execution failed",
            "stderr": e.stderr,
            "stdout": e.stdout,
            "reasoner_output": {"error": "Java execution failed", "stderr": e.stderr, "stdout": e.stdout}
        })

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/visualize', methods=['POST'])
def visualise():
    reasoner_output, output_file_found, timestamp, result, input_json_path = _validate_and_run_reasoner()
    return generate_graphs(output_file_found)

# @app.route('/generate', methods=['POST'])
# def generate():
#     reasoner_output, output_file_found, timestamp, result, input_json_path = _validate_and_run_reasoner()
#     try:
#         global LATEST_REASONER_OUTPUT, LATEST_EXPLANATION_ID
#         LATEST_REASONER_OUTPUT = reasoner_output
#         with CHAT_LOCK:
#             CHAT_HISTORY.clear()
#         LATEST_EXPLANATION_ID = None
#
#         explanation_id = None
#         explanation = None
#         has_error = isinstance(reasoner_output, dict) and "error" in reasoner_output
#         if isinstance(reasoner_output, (list, dict)) and not has_error:
#             explanation_id = os.path.basename(output_file_found) if output_file_found else f"exp_{timestamp}"
#             _store_explanation(explanation_id, "pending")
#             threading.Thread(
#                 target=_generate_explanation_async,
#                 args=(explanation_id, reasoner_output),
#                 daemon=True,
#             ).start()
#             explanation = "Generating explanation..."
#             LATEST_EXPLANATION_ID = explanation_id
#
#         response_data = {
#             "stdout": result.stdout.strip(),
#             "stderr": result.stderr.strip(),
#             "used_input_json": os.path.basename(input_json_path),
#             "reasoner_output": reasoner_output,
#             "explanation": explanation,
#         }
#
#         # Only include output_json if file was found
#         if output_file_found:
#             response_data["output_json"] = os.path.basename(output_file_found)
#         if explanation_id:
#             response_data["explanation_id"] = explanation_id
#
#         return jsonify(response_data)
#
#     except subprocess.CalledProcessError as e:
#         return jsonify({
#             "error": "Java execution failed",
#             "stderr": e.stderr,
#             "stdout": e.stdout,
#             "reasoner_output": {"error": "Java execution failed", "stderr": e.stderr, "stdout": e.stdout}
#         })

# @app.route('/download/<path:filename>')
# def download_file(filename):
#     output_dir = app.config['OUTPUT_FOLDER']
#     return send_from_directory(output_dir, filename, as_attachment = True)

# @app.route('/explanation/<path:explanation_id>')
# def explanation_status(explanation_id):
#     with EXPLANATION_LOCK:
#         data = EXPLANATION_STORE.get(explanation_id)
#     if not data:
#         return jsonify({"status": "missing"}), 404
#     if data["status"] in {"pending", "running"}:
#         elapsed = time.time() - data.get("updated_at", time.time())
#         if elapsed > EXPLANATION_TIMEOUT_SEC:
#             fallback = data.get("fallback")
#             if fallback:
#                 _store_explanation(
#                     explanation_id,
#                     "ready",
#                     explanation=(
#                         f"{fallback}\n\n"
#                         "LLM timed out; showing a baseline explanation. "
#                         "Try again or reduce generation length."
#                     ),
#                 )
#             else:
#                 _store_explanation(
#                     explanation_id,
#                     "error",
#                     error="LLM explanation timed out. Try again or reduce generation length.",
#                 )
#             with EXPLANATION_LOCK:
#                 data = EXPLANATION_STORE.get(explanation_id)
#     return jsonify(data)
#
# @app.route('/chat', methods=['POST'])
# def chat():
#     payload = request.get_json(silent=True) or {}
#     message = payload.get("message", "").strip()
#     if not message:
#         return jsonify({"reply": "Please enter a question."})
#     try:
#         with CHAT_LOCK:
#             explanation_context = _get_latest_explanation_context() if LATEST_REASONER_OUTPUT else None
#             _ensure_explanation_system_message(explanation_context)
#             if LATEST_REASONER_OUTPUT and not _history_has_input_json():
#                 chat_input = f"{message}\n\nINPUT JSON:\n{json.dumps(LATEST_REASONER_OUTPUT, indent=2)}"
#             else:
#                 chat_input = message
#             CHAT_HISTORY.append({"role": "user", "content": chat_input})
#             reply, errors = generate_reply(CHAT_HISTORY)
#             CHAT_HISTORY.append({"role": "assistant", "content": reply})
#         if errors:
#             reply = reply if reply else "Chat response failed validation."
#     except Exception as exc:
#         logging.exception("LLM chat failed: %s", exc)
#         reply = "Chat is unavailable right now."
#     return jsonify({"reply": reply})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)
