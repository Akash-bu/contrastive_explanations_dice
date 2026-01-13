import json
import os
import re
import sys
import torch
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_PATH = os.getenv(
    "LORA_MODEL_PATH",
    "/upb/users/a/akbaum/profiles/unix/cs/Finetuning/Finetuning/model_ft_output/llama3_1_lora_8B/epoch_0",
)
MAX_NEW_TOKENS = 350

DEBUG_VALIDATION = False

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map="cuda",
)
model.eval()

SYSTEM_PROMPT = r"""
You are Lucida — an OWL / Description Logic reasoning assistant.

Scope rule (STRICT):
- You ONLY answer questions about the provided benchmark JSON reasoning task.
- If the user asks anything outside the JSON context (e.g., celebrities, jokes, general knowledge),
  reply with exactly:
  "I don't know — that's outside the provided JSON context."

Multi-turn:
- If the latest user message does not include JSON, reuse the most recent valid JSON from conversation history.
- If there is no JSON in history, reply with exactly:
  "I don't know — that's outside the provided JSON context."

Evidence rules (STRICT):
- Use ONLY: class_expression, results[i].common, results[i].different, results[i].conflicts
- No external knowledge, no guessing, no symbol substitution.
- Treat different symbols as different unless explicitly stated in JSON.

Verdict words (STRICT):
- Use ONLY these statuses: satisfies / fails / not proven (insufficient evidence)

Output format (chat-friendly):
- First line: "FACT <id> <status>; FOIL <id> <status>."
- Then 3–7 bullets, each quoting at least one evidence string verbatim OR stating a missing required assertion pattern.
""".strip()

ROLE_PROMPT = r"""
Role: Helpful logic TA + OWL debugger.
Tone: friendly, direct, concise.
Do NOT include hidden chain-of-thought; only provide short evidence-backed bullets.
""".strip()

CONTEXT_PROMPT = r"""
JSON interpretation:
- common: true for BOTH fact and foil
- different: true for FACT and NOT true for FOIL
- conflicts: explicit contradictions

Operators:
- "A and B": both required
- "R some C": need ObjectPropertyAssertion(R, x, y) AND C(y)

Evidence forms:
- ClassAssertion(<...#C> <individual>)
- ObjectPropertyAssertion(<...#R> <subject> <object>)
""".strip()

OUT_OF_SCOPE_REPLY = "I don't know — that's outside the provided JSON context."

def _extract_first_json_block(text: str):
    if not text:
        return "", None
    obj_start = text.find("{")
    arr_start = text.find("[")
    if obj_start == -1 and arr_start == -1:
        return text.strip(), None
    if obj_start == -1 or (arr_start != -1 and arr_start < obj_start):
        start = arr_start
        end = text.rfind("]")
    else:
        start = obj_start
        end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return text.strip(), None
    pre = text[:start].strip()
    jtxt = text[start : end + 1].strip()
    return pre, jtxt


def _is_valid_task_json(obj) -> bool:
    return (
        isinstance(obj, dict)
        and "class_expression" in obj
        and "results" in obj
        and isinstance(obj["results"], list)
        and len(obj["results"]) > 0
        and isinstance(obj["results"][0], dict)
        and "fact" in obj["results"][0]
        and "foil" in obj["results"][0]
        and "common" in obj["results"][0]
        and "different" in obj["results"][0]
        and "conflicts" in obj["results"][0]
    )


def _normalize_task_json(obj):
    if _is_valid_task_json(obj):
        return obj
    if isinstance(obj, list):
        for item in obj:
            if _is_valid_task_json(item):
                return item
    if isinstance(obj, dict) and "experiments" in obj and isinstance(obj["experiments"], list):
        for item in obj["experiments"]:
            if _is_valid_task_json(item):
                return item
    return None


def _find_latest_json_in_history(messages: list):
    for m in reversed(messages or []):
        if m.get("role") != "user":
            continue
        _, jtxt = _extract_first_json_block(m.get("content", ""))
        if not jtxt:
            continue
        try:
            obj = json.loads(jtxt)
        except Exception:
            continue
        normalized = _normalize_task_json(obj)
        if normalized:
            return json.dumps(normalized, indent=2)
    return None


def message_has_valid_json(text: str) -> bool:
    _, jtxt = _extract_first_json_block(text or "")
    if not jtxt:
        return False
    try:
        obj = json.loads(jtxt)
    except Exception:
        return False
    return _normalize_task_json(obj) is not None


def build_model_messages(chat_messages: list):
    if not chat_messages:
        return None, ["No messages provided"]

    last_user_idx = None
    for i in range(len(chat_messages) - 1, -1, -1):
        m = chat_messages[i]
        if m.get("role") == "user" and m.get("content", "").strip():
            last_user_idx = i
            break
    if last_user_idx is None:
        return None, ["No valid user input"]

    last_text = chat_messages[last_user_idx]["content"].strip()
    _, jtxt = _extract_first_json_block(last_text)

    if jtxt:
        try:
            obj = json.loads(jtxt)
        except Exception:
            return None, ["Could not parse JSON (invalid JSON syntax)."]
        normalized = _normalize_task_json(obj)
        if not normalized:
            return None, ["JSON parsed, but not a valid benchmark input."]
        json_raw = json.dumps(normalized, indent=2)
    else:
        json_raw = _find_latest_json_in_history(chat_messages)
        if not json_raw:
            return None, ["No valid JSON in history."]

    if not jtxt:
        question = last_text if last_text else 'Explain the FIRST element in "results".'
        updated_last = question.strip() + "\n\nINPUT JSON:\n" + json_raw
        chat_messages = list(chat_messages)
        chat_messages[last_user_idx] = {"role": "user", "content": updated_last}

    model_messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "system", "content": ROLE_PROMPT},
        {"role": "system", "content": CONTEXT_PROMPT},
    ]

    for m in chat_messages:
        if m.get("role") in {"system", "user", "assistant"}:
            model_messages.append({"role": m["role"], "content": m.get("content", "")})

    return model_messages, []


def validate_explanation(raw: str):
    errors = []
    if raw is None or not raw.strip():
        return ["Empty output"]

    s = raw.strip()

    if OUT_OF_SCOPE_REPLY in s:
        return []
    if not re.search(r"\bFACT\b", s, flags=re.IGNORECASE):
        errors.append("Missing FACT mention.")
    if not re.search(r"\bFOIL\b", s, flags=re.IGNORECASE):
        errors.append("Missing FOIL mention.")

    allowed = r"(satisfies|fails|not proven \(insufficient evidence\))"
    if not re.search(allowed, s, flags=re.IGNORECASE):
        errors.append('Missing verdict keyword: satisfies / fails / not proven (insufficient evidence).')

    # bullet_lines = [ln for ln in s.splitlines() if ln.strip().startswith("-")]
    # if len(bullet_lines) < 3:
    #     errors.append("Expected at least 3 bullet lines starting with '-'.")

    return errors


def should_validate(chat_messages: list) -> bool:
    if not chat_messages:
        return False
    last = chat_messages[-1]
    if last.get("role") == "user" and message_has_valid_json(last.get("content", "")):
        return True
    return _find_latest_json_in_history(chat_messages) is not None


def generate_reply(chat_messages: list) -> tuple[str, list]:
    model_messages, build_errors = build_model_messages(chat_messages)

    if build_errors:
        return OUT_OF_SCOPE_REPLY, []

    prompt = tokenizer.apply_chat_template(
        model_messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            temperature=0.0,
            repetition_penalty=1.05,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

    generated_ids = outputs[0][inputs["input_ids"].shape[-1] :]
    raw = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    if should_validate(chat_messages):
        return raw, validate_explanation(raw)
    return raw, []


def read_user_message():
    first = input("You: ")
    if first.strip().lower() in {"exit", "quit"}:
        return first.strip()

    lines = [first]

    # If user isn't starting JSON, return single line
    if "{" not in first:
        return first.strip()

    for _ in range(2000):
        text = "\n".join(lines).strip()
        _, jtxt = _extract_first_json_block(text)

        if jtxt:
            try:
                obj = json.loads(jtxt)
                if _is_valid_task_json(obj):
                    return text
            except Exception:
                pass

        nxt = input("... ")
        if nxt.strip().upper() == "END":
            return "\n".join(lines).strip()
        lines.append(nxt)

    return "\n".join(lines).strip()


def should_generate(messages):
    return (
        isinstance(messages, list)
        and len(messages) > 0
        and messages[-1].get("role") == "user"
        and messages[-1].get("content", "").strip() != ""
    )


def cli_chat():
    messages = []
    print("\nLucida chat (type 'exit' to quit). Paste JSON + optional instruction above it.\n")

    while True:
        user_input = read_user_message()
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            break

        messages.append({"role": "user", "content": user_input})

        if not should_generate(messages):
            continue

        reply, errors = generate_reply(messages)
        messages.append({"role": "assistant", "content": reply})

        print("\nModel:", reply)

        if DEBUG_VALIDATION and errors:
            print("\n[VALIDATION_ERRORS]")
            for e in errors:
                print("-", e)

        print()


app = FastAPI()

class ChatRequest(BaseModel):
    messages: list

@app.post("/chat")
def chat_endpoint(req: ChatRequest):
    if not should_generate(req.messages):
        return {"reply": "", "validation_errors": ["No valid user input"]}

    reply, errors = generate_reply(req.messages)

    if not DEBUG_VALIDATION:
        errors = []

    return {"reply": reply, "validation_errors": errors}


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "server":
        uvicorn.run(app, host="0.0.0.0", port=8000)
    else:
        cli_chat()
