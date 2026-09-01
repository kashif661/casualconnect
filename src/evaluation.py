from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Tuple


EXPECTED_LABELS = {
    "copa": {"choice1", "choice2"},
    "ecqa": {"A", "B", "C", "D", "E"},
    "cladder": {"yes", "no"},
}


def normalize_label(dataset: str, value: object) -> Optional[str]:
    text = str(value or "").strip()
    if not text:
        return None
    if dataset == "copa":
        match = re.fullmatch(r"(?:choice|option)?\s*([12])", text, re.IGNORECASE)
        return f"choice{match.group(1)}" if match else None
    if dataset == "ecqa":
        match = re.fullmatch(r"(?:choice|option)?\s*([A-E])", text, re.IGNORECASE)
        return match.group(1).upper() if match else None
    if dataset == "cladder":
        lowered = text.lower()
        return lowered if lowered in {"yes", "no"} else None
    raise ValueError(f"Unsupported dataset: {dataset}")


def extract_prediction(dataset: str, output: str) -> Optional[str]:
    """Extract a benchmark label from a generated answer.

    Prefer the last explicit ``Final answer:`` marker. Conservative fallbacks
    avoid awarding credit for labels merely discussed in an explanation.
    """
    final_matches = re.findall(
        r"final\s+answer\s*:\s*([^\n\r.;,]+)", output, flags=re.IGNORECASE
    )
    for candidate in reversed(final_matches):
        normalized = normalize_label(dataset, candidate.strip())
        if normalized is not None:
            return normalized

    if dataset == "copa":
        declared = re.findall(
            r"\b(?:best|correct|final)\s+(?:answer|choice)\s*(?:is|:)\s*"
            r"(?:choice|option)?\s*([12])\b",
            output,
            re.IGNORECASE,
        )
        if declared:
            return f"choice{declared[-1]}"
        matches = re.findall(r"\b(?:choice|option)\s*([12])\b", output, re.IGNORECASE)
        return f"choice{matches[-1]}" if matches else None
    if dataset == "ecqa":
        declared = re.findall(
            r"\b(?:best|correct|final)\s+answer\s*(?:is|:)\s*"
            r"(?:choice|option)?\s*([A-E])\b",
            output,
            re.IGNORECASE,
        )
        if declared:
            return declared[-1].upper()
        matches = re.findall(
            r"(?:^|\n)\s*(?:answer\s*:\s*)?(?:choice\s*)?([A-E])(?:\s|$|[.)])",
            output,
            re.IGNORECASE,
        )
        return matches[-1].upper() if matches else None
    if dataset == "cladder":
        declared = re.findall(
            r"\b(?:final|correct)\s+answer\s*(?:is|:)\s*(yes|no)\b",
            output,
            re.IGNORECASE,
        )
        if declared:
            return declared[-1].lower()
        matches = re.findall(
            r"(?:^|\n)\s*(?:answer\s*:\s*)?(yes|no)\b", output, re.IGNORECASE
        )
        return matches[-1].lower() if matches else None
    raise ValueError(f"Unsupported dataset: {dataset}")


def wilson_interval(correct: int, total: int, z: float = 1.96) -> Tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    p = correct / total
    denominator = 1 + (z * z / total)
    center = (p + z * z / (2 * total)) / denominator
    margin = (
        z
        * math.sqrt((p * (1 - p) / total) + (z * z / (4 * total * total)))
        / denominator
    )
    return (max(0.0, center - margin), min(1.0, center + margin))


def summarize_predictions(rows: Iterable[Dict]) -> Dict:
    grouped: Dict[str, List[Dict]] = defaultdict(list)
    all_rows = list(rows)
    for row in all_rows:
        grouped[str(row["dataset"])].append(row)

    metrics: Dict[str, Dict] = {}
    for dataset, dataset_rows in sorted(grouped.items()):
        total = len(dataset_rows)
        correct = sum(bool(row["correct"]) for row in dataset_rows)
        parsed = sum(row.get("prediction") is not None for row in dataset_rows)
        low, high = wilson_interval(correct, total)
        metrics[dataset] = {
            "total": total,
            "correct": correct,
            "accuracy": correct / total if total else 0.0,
            "parsed_predictions": parsed,
            "parse_rate": parsed / total if total else 0.0,
            "accuracy_ci95": [low, high],
        }

    total = len(all_rows)
    correct = sum(bool(row["correct"]) for row in all_rows)
    parsed = sum(row.get("prediction") is not None for row in all_rows)
    low, high = wilson_interval(correct, total)
    metrics["overall_micro"] = {
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "parsed_predictions": parsed,
        "parse_rate": parsed / total if total else 0.0,
        "accuracy_ci95": [low, high],
    }
    dataset_accuracies = [
        value["accuracy"]
        for key, value in metrics.items()
        if key not in {"overall_micro", "overall_macro"}
    ]
    metrics["overall_macro"] = {
        "datasets": len(dataset_accuracies),
        "accuracy": (
            sum(dataset_accuracies) / len(dataset_accuracies)
            if dataset_accuracies
            else 0.0
        ),
        "note": "Unweighted mean of per-dataset accuracies",
    }
    return metrics
