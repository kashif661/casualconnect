
import os
import sys
import json
import random
from typing import Dict, List, Tuple

# --- Make project root importable so "import src" works ---
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.knowledge import build_index, retrieve
from src.prompt import build_c2p_input_prompt


# -----------------------
# Config (edit as needed)
# -----------------------
SEED = 42
TOP_K = 5

# Split for CLadder (only has train.jsonl)
CLADDER_VAL_RATIO = 0.10

# Optional: cap dataset sizes for faster experiments (set None for full)
MAX_COPA_TRAIN = None
MAX_ECQA_TRAIN = None
MAX_CLADDER_TRAIN = None

# Output paths
OUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
TRAIN_OUT = os.path.join(OUT_DIR, "train.jsonl")
VAL_OUT = os.path.join(OUT_DIR, "val.jsonl")


def read_jsonl(path: str) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: str, rows: List[Dict]):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_kb_from_metadata() -> object:
    """
    Loads texts from data/knowledge_index.json and rebuilds a FAISS index.
    (We store only metadata on disk, rebuild index at runtime.)
    """
    meta_path = os.path.join(PROJECT_ROOT, "data", "knowledge_index.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    kb = build_index(meta["texts"], model_name=meta["model_name"])
    return kb


def make_target(example: Dict, dataset_name: str) -> str:
    """
    Training target text (what the model should output).

    - ECQA: use gold_explanation as the main supervision signal.
      (Optionally include the gold answer too, if present.)
    - COPA/CLadder: weak supervision (they usually don't provide explanations).
      We'll keep the target minimal to avoid injecting wrong explanations.
    """
    gold_answer = (example.get("gold_answer") or "").strip()
    gold_expl = example.get("gold_explanation")

    if dataset_name == "ecqa":
        # Best: teach explanation; optionally nudge answer
        if gold_expl and str(gold_expl).strip():
            if gold_answer:
                return f"{gold_expl.strip()}\n\nFinal answer: {gold_answer}"
            return gold_expl.strip()
        # Fallback if explanation missing
        return f"Final answer: {gold_answer}" if gold_answer else ""

    # Weak supervision for causal-choice datasets:
    # Keep it as a short "final answer" label only.
    if gold_answer:
        return f"Final answer: {gold_answer}"
    return ""


def build_pair(kb, example: Dict, dataset_name: str) -> Dict:
    """
    Converts a dataset example into:
      prompt = (G² retrieval + C²P structured INPUT prompt)
      response = target text (supervised signal)
    """
    query = example["query"]
    retrieved = retrieve(kb, query, top_k=TOP_K)
    prompt = build_c2p_input_prompt(query, retrieved)

    response = make_target(example, dataset_name)

    return {
        "dataset": dataset_name,
        "id": example.get("id", ""),
        "prompt": prompt,
        "response": response,
        "meta": {
            "top_k": TOP_K,
            "retrieved": [t for (t, s) in retrieved],  # store retrieved texts for debugging
        },
    }


def maybe_cap(rows: List[Dict], cap: int | None) -> List[Dict]:
    if cap is None:
        return rows
    return rows[:cap]


def split_train_val(rows: List[Dict], val_ratio: float, seed: int) -> Tuple[List[Dict], List[Dict]]:
    rng = random.Random(seed)
    rows = rows.copy()
    rng.shuffle(rows)
    n_val = max(1, int(len(rows) * val_ratio))
    val_rows = rows[:n_val]
    train_rows = rows[n_val:]
    return train_rows, val_rows


def main():
    random.seed(SEED)
    os.makedirs(OUT_DIR, exist_ok=True)

    # -----------------------
    # 1) Load local datasets
    # -----------------------
    copa_train = read_jsonl(os.path.join(PROJECT_ROOT, "data", "datasets", "copa", "train.jsonl"))
    copa_val = read_jsonl(os.path.join(PROJECT_ROOT, "data", "datasets", "copa", "validation.jsonl"))

    ecqa_train = read_jsonl(os.path.join(PROJECT_ROOT, "data", "datasets", "ecqa", "train.jsonl"))
    ecqa_val = read_jsonl(os.path.join(PROJECT_ROOT, "data", "datasets", "ecqa", "validation.jsonl"))

    cladder_all = read_jsonl(os.path.join(PROJECT_ROOT, "data", "datasets", "cladder", "train.jsonl"))
    cladder_train, cladder_val = split_train_val(cladder_all, CLADDER_VAL_RATIO, SEED)

    # Optional caps for speed
    copa_train = maybe_cap(copa_train, MAX_COPA_TRAIN)
    ecqa_train = maybe_cap(ecqa_train, MAX_ECQA_TRAIN)
    cladder_train = maybe_cap(cladder_train, MAX_CLADDER_TRAIN)

    print(f"COPA:   train={len(copa_train)} val={len(copa_val)}")
    print(f"ECQA:   train={len(ecqa_train)} val={len(ecqa_val)}")
    print(f"CLadder:train={len(cladder_train)} val(split)={len(cladder_val)}")

    # -----------------------
    # 2) Load knowledge index
    # -----------------------
    kb = load_kb_from_metadata()
    print("Knowledge index loaded. Entries:", len(kb.texts))

    # -----------------------
    # 3) Build prompt→target pairs
    # -----------------------
    train_pairs: List[Dict] = []
    val_pairs: List[Dict] = []

    # Train
    for ex in copa_train:
        train_pairs.append(build_pair(kb, ex, "copa"))
    for ex in ecqa_train:
        train_pairs.append(build_pair(kb, ex, "ecqa"))
    for ex in cladder_train:
        train_pairs.append(build_pair(kb, ex, "cladder"))

    # Val
    for ex in copa_val:
        val_pairs.append(build_pair(kb, ex, "copa"))
    for ex in ecqa_val:
        val_pairs.append(build_pair(kb, ex, "ecqa"))
    for ex in cladder_val:
        val_pairs.append(build_pair(kb, ex, "cladder"))

    # Shuffle final sets
    rng = random.Random(SEED)
    rng.shuffle(train_pairs)
    rng.shuffle(val_pairs)

    # -----------------------
    # 4) Write outputs
    # -----------------------
    write_jsonl(TRAIN_OUT, train_pairs)
    write_jsonl(VAL_OUT, val_pairs)

    print("\nWrote:")
    print(" -", TRAIN_OUT, "rows=", len(train_pairs))
    print(" -", VAL_OUT, "rows=", len(val_pairs))

    # Quick sanity
    sample = train_pairs[0]
    print("\nSample record keys:", sample.keys())
    print("Sample dataset:", sample["dataset"])
    print("Sample response:", (sample["response"][:200] + "...") if len(sample["response"]) > 200 else sample["response"])
    print("Sample prompt head:\n", sample["prompt"][:500].replace("\n", "\\n"))


if __name__ == "__main__":
    main()

