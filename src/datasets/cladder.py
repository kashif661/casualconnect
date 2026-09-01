
from __future__ import annotations

from typing import Dict, List, Optional

from datasets import load_dataset


def _load_cladder_hf(split: str):
    """Load the official CLadder release with complete prompts and metadata."""
    official_split = "full_v1.5_default" if split in {"all", "train"} else split
    dataset_name = "causalnlp/CLadder"
    try:
        return load_dataset(dataset_name, split=official_split), dataset_name
    except Exception as exc:
        raise RuntimeError(
            f"Could not load {dataset_name!r} split {official_split!r}. "
            "Do not fall back to question-only mirrors because they omit the "
            "causal world description and invalidate evaluation."
        ) from exc


def _get_text_field(ex: Dict, keys: List[str]) -> Optional[str]:
    for k in keys:
        if k in ex and ex[k] is not None and ex[k] != "":
            return str(ex[k]).strip()
    return None


def _format_query(prompt_text: str) -> str:
    return (
        "Formal Causal Reasoning (CLadder)\n"
        "You are given a self-contained world description with causal relationships and probabilities.\n"
        "Answer the question with causal reasoning.\n\n"
        f"{prompt_text}"
    )


def load_cladder(split: str = "all") -> List[Dict]:
    """
    Returns unified records:
      {id, query, gold_answer, gold_explanation}

    The official release supplies full prompts, yes/no labels, gold reasoning,
    and grouping metadata used to build a leakage-resistant split.
    """
    ds, used_name = _load_cladder_hf(split)

    records: List[Dict] = []
    for i, ex in enumerate(ds):
        prompt_text = _get_text_field(ex, ["prompt"])
        if prompt_text is None:
            raise KeyError(f"Could not find prompt/question text. Keys: {list(ex.keys())}")

        gold = _get_text_field(ex, ["label"])
        if gold is None or gold.lower() not in {"yes", "no"}:
            raise ValueError(f"Invalid CLadder label at row {i}: {gold!r}")

        # robust id
        ex_id = _get_text_field(ex, ["id"])
        if ex_id is None:
            ex_id = f"{split}-{i}"
        else:
            ex_id = f"{split}-{ex_id}"

        records.append(
            {
                "id": ex_id,
                "query": _format_query(prompt_text),
                "gold_answer": gold.lower(),
                "gold_explanation": _get_text_field(ex, ["reasoning"]),
                "group_id": "::".join(
                    [
                        _get_text_field(ex, ["story_id"]) or "unknown-story",
                        _get_text_field(ex, ["graph_id"]) or "unknown-graph",
                    ]
                ),
                "story_id": _get_text_field(ex, ["story_id"]),
                "graph_id": _get_text_field(ex, ["graph_id"]),
                "rung": _get_text_field(ex, ["rung"]),
                "query_type": _get_text_field(ex, ["query_type"]),
                "_source_dataset": used_name,
            }
        )

    return records
