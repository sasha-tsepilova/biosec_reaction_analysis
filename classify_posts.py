import json
from mlx_lm import generate, load
from tqdm import tqdm

INPUT_PATH = "data/posts_with_baseline.jsonl"
OUTPUT_PATH = "data/posts_classified.jsonl"
MODEL_ID = "mlx-community/Qwen3-4B-4bit"

SYSTEM_PROMPT = """You classify Ukrainian Telegram news posts about infectious diseases and vaccination.
Return ONLY a JSON object with one key: "frame".
Allowed values for "frame":
- "outbreak_mortality": Reports disease cases, outbreaks, hospitalizations, deaths, or quarantine warnings WITHOUT focusing on vaccination campaigns.
- "vaccine_policy": Reports vaccine availability, vaccination schedules, 2026 calendar updates, or calls to get vaccinated.
- "mixed": Explicitly discusses BOTH an outbreak/cases AND urges or discusses vaccination.
- "irrelevant": False positive (e.g., animal/pet vaccination, metaphor, or unrelated to human infectious diseases/vaccines).
"""

model, tokenizer = load(MODEL_ID)

def classify_post(text: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Post:\n{text[:1200]}"},
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    raw = generate(model, tokenizer, prompt=prompt, max_tokens=40, verbose=False).strip()
    try:
        start, end = raw.find("{"), raw.rfind("}") + 1
        frame = json.loads(raw[start:end]).get("frame", "irrelevant")
        if frame in {"outbreak_mortality", "vaccine_policy", "mixed", "irrelevant"}:
            return frame
    except Exception:
        pass
    return "parse_error"

with open(INPUT_PATH, "r", encoding="utf-8") as f:
    records = [json.loads(line) for line in f]

with open(OUTPUT_PATH, "w", encoding="utf-8") as out:
    for r in tqdm(records, desc="Classifying"):
        if r["is_related"]:
            r["frame"] = classify_post(r["text"])
        else:
            r["frame"] = "baseline"
        out.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"Done. Saved to {OUTPUT_PATH}")