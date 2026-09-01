from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from datasets import load_dataset


@dataclass
class Example:
    """
    Unified record shape (partial for COPA).
    - query: the question/context to send into your G² retriever + C²P prompt
    - gold_answer: for COPA this will be "choice1" or "choice2"
    - gold_explanation: COPA does not provide explanations, so None
    """
    id: str
    query: str
    gold_answer: str
    gold_explanation: Optional[str] = None


def _format_query(premise: str, question: str, choice1: str, choice2: str) -> str:
    # COPA typically asks: "What was the cause?" or "What happened as a result?"
    # We keep both options in the query so the model can explain and pick.
    return (
        "Causal Question (COPA)\n"
        f"Premise: {premise}\n"
        f"Question: {question}\n"
        f"Choice 1: {choice1}\n"
        f"Choice 2: {choice2}\n"
        "Task: Pick the more plausible choice AND explain the causal reasoning."
    )


def load_copa(split: str = "train") -> List[Dict]:
    """
    Returns a list of dict records in a unified schema:
      {id, query, gold_answer, gold_explanation}

    COPA dataset on Hugging Face is typically: super_glue / copa
    Label convention: 0 -> choice1, 1 -> choice2. Public test examples
    use -1 and are therefore exported without a gold answer.
    """
    ds = load_dataset("super_glue", "copa", split=split)

    records: List[Dict] = []
    for i, ex in enumerate(ds):
        premise = ex["premise"]
        question = ex["question"]  # "cause" or "effect" style question text
        choice1 = ex["choice1"]
        choice2 = ex["choice2"]
        label = int(ex["label"])  # 0 or 1; public test labels are -1
        if label == 0:
            gold_answer = "choice1"
        elif label == 1:
            gold_answer = "choice2"
        else:
            gold_answer = ""
        query = _format_query(premise, question, choice1, choice2)

        ex_id = ex.get("idx")
        if ex_id is None:
            ex_id = f"{split}-{i}"
        else:
            ex_id = f"{split}-{ex_id}"

        records.append(
            {
                "id": ex_id,
                "query": query,
                "gold_answer": gold_answer,
                "gold_explanation": None,
            }
        )

    return records
