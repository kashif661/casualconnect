#!/usr/bin/env python3
import os
import sys
import json

# --- Make project root importable so "import src" works ---
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.knowledge import build_index


def main():
    knowledge_file = os.path.join(PROJECT_ROOT, "data", "knowledge_bank.txt")
    output_file = os.path.join(PROJECT_ROOT, "data", "knowledge_index.json")

    with open(knowledge_file, "r", encoding="utf-8") as f:
        texts = [line.strip() for line in f if line.strip()]

    kb = build_index(texts)

    payload = {"model_name": kb.model_name, "texts": kb.texts}

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Knowledge index metadata saved to {output_file}")
    print(f"Total knowledge entries: {len(texts)}")


if __name__ == "__main__":
    main()
