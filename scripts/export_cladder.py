import os
import sys
import json

# --- Make project root importable so "import src" works ---
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.datasets.cladder import load_cladder


OUT_DIR = os.path.join(PROJECT_ROOT, "data", "datasets", "cladder")
os.makedirs(OUT_DIR, exist_ok=True)


def save_split(split: str):
    rows = load_cladder(split)
    out_path = os.path.join(OUT_DIR, f"{split}.jsonl")

    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Saved {len(rows)} examples to {out_path}")


def main():
    save_split("all")


if __name__ == "__main__":
    main()
