
import os
import sys
import json
import random
from collections import defaultdict
from typing import Dict, List, Set, Tuple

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


EXPECTED_LABELS = {
    "copa": {"choice1", "choice2"},
    "ecqa": {"A", "B", "C", "D", "E"},
    "cladder": {"yes", "no"},
}


def make_target(example: Dict, dataset_name: str) -> str:
    """
    Training target text (what the model should output).

    Explanations are used when the source dataset provides them. Every target
    ends in a machine-parseable ``Final answer:`` line for evaluation.
    """
    gold_answer = (example.get("gold_answer") or "").strip()
    gold_expl = example.get("gold_explanation")

    expected = EXPECTED_LABELS[dataset_name]
    if gold_answer not in expected:
        raise ValueError(
            f"Invalid {dataset_name} label {gold_answer!r} for example "
            f"{example.get('id', '<unknown>')}. Expected one of {sorted(expected)}."
        )

    if gold_expl and str(gold_expl).strip():
        return f"Final answer: {gold_answer}\n\nExplanation:\n{str(gold_expl).strip()}"
    return f"Final answer: {gold_answer}"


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
        "group_id": example.get("group_id"),
        "gold_answer": (example.get("gold_answer") or "").strip(),
        "gold_explanation": example.get("gold_explanation"),
        "prompt": prompt,
        "response": response,
        "meta": {
            "top_k": TOP_K,
            "retrieved": [t for (t, s) in retrieved],  # store retrieved texts for debugging
            "story_id": example.get("story_id"),
            "graph_id": example.get("graph_id"),
            "rung": example.get("rung"),
            "query_type": example.get("query_type"),
        },
    }


def maybe_cap(rows: List[Dict], cap: int | None) -> List[Dict]:
    if cap is None:
        return rows
    return rows[:cap]


def deduplicate_rows(rows: List[Dict], dataset_name: str) -> List[Dict]:
    """Remove exact duplicate queries and reject contradictory supervision."""
    seen: Dict[str, str] = {}
    unique: List[Dict] = []
    for row in rows:
        query = row["query"].strip()
        answer = (row.get("gold_answer") or "").strip()
        if query in seen:
            if seen[query] != answer:
                raise ValueError(
                    f"{dataset_name} contains the same query with conflicting "
                    f"labels: {seen[query]!r} and {answer!r}."
                )
            continue
        seen[query] = answer
        unique.append(row)
    return unique


def remove_validation_overlap(
    train_rows: List[Dict], val_rows: List[Dict], dataset_name: str
) -> List[Dict]:
    """Remove validation queries that are exact duplicates of training queries."""
    train_queries: Set[str] = {row["query"].strip() for row in train_rows}
    cleaned = [row for row in val_rows if row["query"].strip() not in train_queries]
    removed = len(val_rows) - len(cleaned)
    if removed:
        print(f"Removed {removed} overlapping {dataset_name} validation examples")
    return cleaned


def split_train_val_by_group(
    rows: List[Dict], val_ratio: float, seed: int
) -> Tuple[List[Dict], List[Dict]]:
    """Split CLadder by story/graph group to avoid template leakage."""
    grouped: Dict[str, List[Dict]] = defaultdict(list)
    for row in rows:
        group_id = row.get("group_id")
        if not group_id:
            raise ValueError("CLadder row is missing group_id")
        grouped[str(group_id)].append(row)

    rng = random.Random(seed)
    group_ids = sorted(grouped)
    rng.shuffle(group_ids)
    target_val_rows = max(1, round(len(rows) * val_ratio))
    val_group_ids: Set[str] = set()
    current = 0
    for group_id in group_ids:
        if current >= target_val_rows:
            break
        val_group_ids.add(group_id)
        current += len(grouped[group_id])

    train_rows = [row for row in rows if row["group_id"] not in val_group_ids]
    val_rows = [row for row in rows if row["group_id"] in val_group_ids]
    if {row["group_id"] for row in train_rows} & {
        row["group_id"] for row in val_rows
    }:
        raise AssertionError("CLadder group leakage detected")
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

    cladder_all = read_jsonl(os.path.join(PROJECT_ROOT, "data", "datasets", "cladder", "all.jsonl"))

    copa_train = deduplicate_rows(copa_train, "COPA")
    copa_val = deduplicate_rows(copa_val, "COPA")
    copa_val = remove_validation_overlap(copa_train, copa_val, "COPA")

    ecqa_train = deduplicate_rows(ecqa_train, "ECQA")
    ecqa_val = deduplicate_rows(ecqa_val, "ECQA")
    ecqa_val = remove_validation_overlap(ecqa_train, ecqa_val, "ECQA")

    cladder_all = deduplicate_rows(cladder_all, "CLadder")
    cladder_train, cladder_val = split_train_val_by_group(
        cladder_all, CLADDER_VAL_RATIO, SEED
    )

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
