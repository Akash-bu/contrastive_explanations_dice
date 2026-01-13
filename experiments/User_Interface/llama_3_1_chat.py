import os
import re
from functools import lru_cache

import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def extract_all_fact_foil_blocks(file_path):
    """
    Parses a log file to extract contrastive explanation blocks.
    Returns a list of dicts with keys:
      class_expression, common, fact_name, foil_name,
      fact_mappings, foil_mappings, difference_axioms, conflicts
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        raw = [ln.rstrip('\n') for ln in f]

    # Flatten multi-line CEP entries
    lines = []
    i = 0
    while i < len(raw):
        ln = raw[i].strip()
        if ln.startswith("CEP:") and "Fact:" not in ln:
            ce_parts = [ln]
            i += 1
            while i < len(raw):
                nxt = raw[i].strip()
                if any(nxt.startswith(tok) for tok in (
                        "Fact:", "Foil:", "CE: Common:", "Fact mapping:",
                        "Foil mapping:", "Different:", "Conflicts:", "CEP:"
                    )):
                    break
                ce_parts.append(nxt)
                i += 1
            lines.append(" ".join(ce_parts))
        else:
            lines.append(ln)
            i += 1

    blocks = []
    current = {"class_expression": None, "common": None, "fact_name": None,
               "foil_name": None, "fact_mappings": {}, "foil_mappings": {},
               "difference_axioms": [], "conflicts": None}

    for ln in lines:
        ln = ln.strip()
        if ln.startswith("CEP:") and "ClassExpression:" in ln:
            if "Fact:" in ln and "Foil:" in ln:
                m = re.match(r"CEP:\s*ClassExpression:(.+?),\s*Fact:\s*([^,]+),\s*Foil:\s*(\S+)", ln)
                if m:
                    current["class_expression"] = re.sub(r"\s+", " ", m.group(1).strip())
                    current["fact_name"] = m.group(2).strip()
                    current["foil_name"] = m.group(3).strip()
                    continue
            ce = ln.split("ClassExpression:", 1)[1].strip()
            current["class_expression"] = re.sub(r"\s+", " ", ce)
            continue

        if ln.startswith("Fact:"):
            current["fact_name"] = ln.split("Fact:", 1)[1].strip()
            continue
        if ln.startswith("Foil:"):
            current["foil_name"] = ln.split("Foil:", 1)[1].strip()
            continue
        if ln.startswith("CE: Common:"):
            current["common"] = ln.split("CE: Common:", 1)[1].strip()
            continue
        if ln.startswith("Fact mapping:"):
            for p in ln.split("Fact mapping:", 1)[1].split(", "):
                if "->" in p:
                    var, val = p.split("->", 1)
                    current["fact_mappings"][var.strip()] = val.strip()
            continue
        if ln.startswith("Foil mapping:"):
            for p in ln.split("Foil mapping:", 1)[1].split(", "):
                if "->" in p:
                    var, val = p.split("->", 1)
                    current["foil_mappings"][var.strip()] = val.strip()
            continue
        if ln.startswith("Different:"):
            diff = ln.split("Different:", 1)[1].strip()
            if diff:
                current["difference_axioms"].append(diff)
            continue
        if ln.startswith("Conflicts:"):
            conf = ln.split("Conflicts:", 1)[1].strip() or None
            current["conflicts"] = conf
            blocks.append(current)
            current = {"class_expression": None, "common": None, "fact_name": None,
                       "foil_name": None, "fact_mappings": {}, "foil_mappings": {},
                       "difference_axioms": [], "conflicts": None}
            continue

    if any([current["class_expression"], current["common"], current["fact_name"],
            current["foil_name"], current["difference_axioms"], current["conflicts"]]):
        blocks.append(current)

    return blocks


MODEL_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "Models",
    "llama3_1_lora_adapter",
)


def _load_model():
    adapter_path = os.getenv("LLAMA_ADAPTER_PATH", MODEL_DIR)
    if not os.path.exists(adapter_path):
        raise FileNotFoundError(f"LoRA adapter not found at {adapter_path}")

    peft_config = PeftConfig.from_pretrained(adapter_path)
    base_model_name = os.getenv("LLAMA_BASE_MODEL", peft_config.base_model_name_or_path)

    tokenizer = AutoTokenizer.from_pretrained(adapter_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if torch.backends.mps.is_available():
        device = "mps"
    else:
        raise RuntimeError("MPS is not available. This configuration requires Apple Silicon with MPS enabled.")

    dtype = torch.float16 if device in ("cuda", "mps") else torch.float32

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=dtype,
        device_map=None,
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.to(device)
    model.eval()
    return model, tokenizer


@lru_cache(maxsize=1)
def _get_model():
    return _load_model()


def _build_chat_input(tokenizer, messages):
    if hasattr(tokenizer, "apply_chat_template"):
        encoded = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_attention_mask=True,
            return_dict=True,
        )
        if hasattr(encoded, "input_ids"):
            return encoded.input_ids, encoded.attention_mask
        return encoded["input_ids"], encoded["attention_mask"]
    prompt = "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"
    encoded = tokenizer(prompt, return_tensors="pt")
    return encoded.input_ids, encoded.attention_mask


def _generate_response(messages, max_new_tokens=200, temperature=0.4, top_p=0.9):
    model, tokenizer = _get_model()
    input_ids, attention_mask = _build_chat_input(tokenizer, messages)
    device = next(model.parameters()).device
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=temperature > 0,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = output_ids[0][input_ids.shape[-1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def generate_explanation_from_log(log_file, fact, foil):
    """
    Reads a log file, filters for the given fact and foil, and returns the generated explanation string.
    """

    print("generate_explanation_from_log() CALLED")
    print("log_file:", log_file)
    print("fact:", fact)
    print("foil:", foil)
    print("provider: local-llama3.1")

    blocks = extract_all_fact_foil_blocks(log_file)
    print(f"Found {len(blocks)} explanation blocks")

    for b in blocks:
        print("Block:", b['fact_name'], b['foil_name'])

    blocks = extract_all_fact_foil_blocks(log_file)
    # find matching block
    blk = next((b for b in blocks if b['fact_name'] == fact and b['foil_name'] == foil), None)
    if not blk:
        return f"No contrastive explanation found for Fact '{fact}' and Foil '{foil}'."

    prompt = (
        f"You are given a contrastive explanation block for Fact '{fact}' vs Foil '{foil}'.\n"
        f"ClassExpression: {blk['class_expression']}\n"
        f"Common: {blk['common']}\n"
        f"Fact mapping: {blk['fact_mappings']}\n"
        f"Foil mapping: {blk['foil_mappings']}\n"
        f"Different: {blk['difference_axioms']}\n"
        f"Conflicts: {blk['conflicts']}\n\n"
        "Generate a concise natural language explanation:\n"
        "- why the fact holds\n"
        "- why the foil does not\n"
        "- the key difference and conflicts.\n"
        "Mention all instance names. Do not include block markers."
    )

    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant that writes clear, concise contrastive explanations. "
                "Use only the provided evidence and avoid speculation."
            ),
        },
        {"role": "user", "content": prompt},
    ]
    return _generate_response(messages)


def _pick_first_result(reasoner_output):
    if isinstance(reasoner_output, list):
        for experiment in reasoner_output:
            if not isinstance(experiment, dict):
                continue
            results = experiment.get("results")
            if isinstance(results, list) and results:
                return experiment, results[0]
        return None, None
    if isinstance(reasoner_output, dict):
        results = reasoner_output.get("results")
        if isinstance(results, list) and results:
            return reasoner_output, results[0]
    return None, None


def generate_explanation_from_reasoner_output(reasoner_output):
    experiment, result = _pick_first_result(reasoner_output)
    if not experiment or not result:
        return "No explanation available for the provided reasoner output."

    prompt = (
        "You are given a contrastive explanation result.\n"
        f"ClassExpression: {experiment.get('class_expression')}\n"
        f"Fact: {result.get('fact')}\n"
        f"Foil: {result.get('foil')}\n"
        f"Common: {result.get('common')}\n"
        f"Different: {result.get('different')}\n"
        f"Fact mapping: {result.get('fact_mapping')}\n"
        f"Foil mapping: {result.get('foil_mapping')}\n"
        f"Conflicts: {result.get('conflicts')}\n\n"
        "Write a short natural-language explanation:\n"
        "- why the fact holds\n"
        "- why the foil does not\n"
        "- the key differences and conflicts.\n"
        "Mention all instance names."
    )

    messages = [
        {
            "role": "system",
            "content": (
                "You are Lucida, an expert contrastive explanations assistant. "
                "Be concise and faithful to the given data."
            ),
        },
        {"role": "user", "content": prompt},
    ]
    return _generate_response(messages)


def generate_chat_reply(message, context):
    system_prompt = (
        "You are Lucida, a helpful assistant for contrastive explanations. "
        "Use the provided context to answer. If the context does not contain the answer, "
        "say you do not have enough information."
    )
    if context:
        user_prompt = f"Context:\n{context}\n\nQuestion:\n{message}"
    else:
        user_prompt = message

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    return _generate_response(messages, max_new_tokens=256, temperature=0.3)
