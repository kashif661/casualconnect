
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from datasets import load_dataset


def _load_cladder_hf(split: str):
    """
    CLadder dataset IDs vary by casing / namespace.
    We'll try common IDs in order.
    """
    candidates = [
        "causal-nlp/CLadder",   # seen on HF
        "causalNLP/cladder",    # referenced by paper pages / repo
        "tasksource/cladder",   # sometimes mirrored
    ]
    last_err = None
    for name in candidates:
        try:
            return load_dataset(name, split=split), name
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Could not load CLadder from any of: {candidates}. Last error: {last_err}")


def _get_text_field(ex: Dict, keys: List[str]) -> Optional[str]:
    for k in keys:
        if k in ex and ex[k] is not None and ex[k] != "":
            return str(ex[k]).strip()
    return None


def _format_query(prompt_text: str) -> str:
    # CLadder prompts are already rich "world + probabilities + question".
    # We keep them intact because your G² retriever + C²P input structuring happens after.
    return (
        "Formal Causal Reasoning (CLadder)\n"
        "You are given a self-contained world description with causal relationships and probabilities.\n"
        "Answer the question with causal reasoning.\n\n"
        f"{prompt_text}"
    )


def load_cladder(split: str = "train") -> List[Dict]:
    """
    Returns unified records:
      {id, query, gold_answer, gold_explanation}

    CLadder is mostly yes/no.
    gold_explanation is not provided -> None
    """
    ds, used_name = _load_cladder_hf(split)

    records: List[Dict] = []
    for i, ex in enumerate(ds):
        # Common CLadder fields: may include 'prompt', 'question', 'input', etc.
        prompt_text = (
            _get_text_field(ex, ["prompt", "input", "text"])
            or _get_text_field(ex, ["question"])
        )
        if prompt_text is None:
            raise KeyError(f"Could not find prompt/question text. Keys: {list(ex.keys())}")

        # Labels: may be "yes"/"no", True/False, or 0/1
        gold = _get_text_field(ex, ["label", "answer", "gold", "output"])
        if gold is None and "label" in ex:
            gold = str(ex["label"])

        # robust id
        ex_id = _get_text_field(ex, ["id", "idx", "qid", "question_id"])
        if ex_id is None:
            ex_id = f"{split}-{i}"
        else:
            ex_id = f"{split}-{ex_id}"

        records.append(
            {
                "id": ex_id,
                "query": _format_query(prompt_text),
                "gold_answer": gold if gold is not None else "",
                "gold_explanation": None,
                "_source_dataset": used_name,
            }
        )

    return records
