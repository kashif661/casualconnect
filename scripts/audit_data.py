#!/usr/bin/env python3
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_LABELS = {
    "copa": {"choice1", "choice2"},
    "ecqa": {"A", "B", "C", "D", "E"},
    "cladder": {"yes", "no"},
}


def read_jsonl(path: Path) -> List[Dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main() -> None:
    errors: List[str] = []
    knowledge_lines = [
        line.strip()
        for line in (PROJECT_ROOT / "data" / "knowledge_bank.txt").read_text().splitlines()
        if line.strip()
    ]
    if not knowledge_lines:
        errors.append("knowledge_bank.txt is empty")
    if any("EOF" in line or line.startswith("cat >") for line in knowledge_lines):
        errors.append("knowledge_bank.txt contains shell-command artifacts")
    index_metadata = json.loads(
        (PROJECT_ROOT / "data" / "knowledge_index.json").read_text()
    )
    if index_metadata.get("texts") != knowledge_lines:
        errors.append("knowledge_index.json does not match knowledge_bank.txt")

    splits = {
        name: read_jsonl(PROJECT_ROOT / "data" / "processed" / f"{name}.jsonl")
        for name in ("train", "val")
    }
    prompt_maps = {}
    group_maps = {}
    for split, rows in splits.items():
        counts = Counter(str(row.get("dataset")) for row in rows)
        print(f"{split}: rows={len(rows)} datasets={dict(sorted(counts.items()))}")
        prompts = defaultdict(set)
        groups = defaultdict(set)
        for row in rows:
            dataset = str(row.get("dataset"))
            row_id = row.get("id", "<missing-id>")
            gold = str(row.get("gold_answer") or "").strip()
            if dataset not in EXPECTED_LABELS:
                errors.append(f"{split}/{row_id}: unsupported dataset {dataset!r}")
                continue
            if gold not in EXPECTED_LABELS[dataset]:
                errors.append(f"{split}/{dataset}/{row_id}: invalid gold label {gold!r}")
            response = str(row.get("response") or "").strip()
            if not response:
                errors.append(f"{split}/{dataset}/{row_id}: empty response")
            elif f"Final answer: {gold}" not in response:
                errors.append(f"{split}/{dataset}/{row_id}: response/gold mismatch")
            prompt = str(row.get("prompt") or "").strip()
            if not prompt:
                errors.append(f"{split}/{dataset}/{row_id}: empty prompt")
            prompts[(dataset, prompt)].add(gold)
            if row.get("group_id"):
                groups[dataset].add(str(row["group_id"]))

        conflicts = [key for key, labels in prompts.items() if len(labels) > 1]
        if conflicts:
            errors.append(f"{split}: {len(conflicts)} prompt groups have conflicting labels")
        prompt_maps[split] = set(prompts)
        group_maps[split] = groups

    overlap = prompt_maps["train"] & prompt_maps["val"]
    if overlap:
        errors.append(f"train/val contain {len(overlap)} exact overlapping prompts")

    cladder_group_overlap = group_maps["train"]["cladder"] & group_maps["val"]["cladder"]
    if cladder_group_overlap:
        errors.append(
            f"train/val share {len(cladder_group_overlap)} CLadder story/graph groups"
        )

    if errors:
        print("\nDATA AUDIT FAILED")
        for error in errors[:50]:
            print(f"- {error}")
        if len(errors) > 50:
            print(f"- ... and {len(errors) - 50} more errors")
        raise SystemExit(1)
    print(f"Knowledge entries: {len(knowledge_lines)}")
    print("DATA AUDIT PASSED")


if __name__ == "__main__":
    main()
