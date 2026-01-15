import os
os.environ["TRANSFORMERS_VERBOSITY"] = "error"  # silence HF warnings
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# -------------------------------------------------
# Load Qwen3-0.6B FP32 (CPU-safe)
# -------------------------------------------------
MODEL_NAME = "Qwen/Qwen3-0.6B"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float32,   # FP32
    device_map=None
)

model.eval()

# -------------------------------------------------
# Prompt Builder (RAG-safe, strict)
# -------------------------------------------------
def build_prompt(sensor_text: str, retrieved_chunks: list[str]) -> str:
    context = "\n".join(f"- {chunk}" for chunk in retrieved_chunks)

    return f"""
You are an automotive predictive maintenance diagnostics assistant.

Use ONLY the provided information.
Do NOT invent faults.
Stop after completing the response.

Sensor Data:
{sensor_text}

Knowledge Base:
{context}

Respond ONLY in this markdown format:

### Probable Fault
### Reasoning
### Maintenance Recommendation
### Urgency

Answer:
""".strip()

# -------------------------------------------------
# Inference
# -------------------------------------------------
def infer(prompt: str, max_new_tokens: int = 400) -> dict:
    inputs = tokenizer(prompt, return_tensors="pt")

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id
        )

    # Decode ONLY generated tokens
    gen_tokens = output_ids[0][inputs["input_ids"].shape[-1]:]
    decoded = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

    # -------------------------------------------------
    # Robust JSON extraction (industry-grade)
    # -------------------------------------------------
    import json

    def extract_json(text: str):
        brace_stack = []
        start_idx = None

        for i, ch in enumerate(text):
            if ch == "{":
                if start_idx is None:
                    start_idx = i
                brace_stack.append(ch)
            elif ch == "}" and brace_stack:
                brace_stack.pop()
                if not brace_stack and start_idx is not None:
                    return text[start_idx:i + 1]

        return None

    json_text = extract_json(decoded)

    # ---------------- Retry once if JSON missing ----------------
    if json_text is None:
        # Force strict JSON retry (safe, deterministic)
        retry_prompt = prompt + "\n\nIMPORTANT: Respond ONLY with valid JSON. Do not include any text."
        inputs = tokenizer(retry_prompt, return_tensors="pt")

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=tokenizer.eos_token_id
            )

        gen_tokens = output_ids[0][inputs["input_ids"].shape[-1]:]
        decoded = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
        json_text = extract_json(decoded)

        if json_text is None:
            raise ValueError("Model failed to produce JSON after retry")

    result = json.loads(json_text)

    # Handle double-encoded JSON (Qwen quirk)
    if isinstance(result, str):
        result = json.loads(result)

    return result
