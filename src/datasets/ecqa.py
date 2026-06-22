
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from datasets import load_dataset


def _get_question(ex: Dict) -> str:
    for k in ["question", "q_text", "query", "prompt"]:
        if k in ex and ex[k]:
            return str(ex[k]).strip()
    raise KeyError(f"Could not find question text. Available keys: {list(ex.keys())}")


def _get_choices(ex: Dict) -> List[Tuple[str, str]]:
    # 1) HF-style "choices"
    if "choices" in ex and ex["choices"]:
        ch = ex["choices"]
        if isinstance(ch, dict) and "label" in ch and "text" in ch:
            return [(str(l), str(t)) for l, t in zip(ch["label"], ch["text"])]
        if isinstance(ch, list):
            out = []
            for item in ch:
                if isinstance(item, dict) and "label" in item and "text" in item:
                    out.append((str(item["label"]), str(item["text"])))
            if out:
                return out

    # 2) q_op1..q_op5
    q_ops = []
    for i in range(1, 6):
        k = f"q_op{i}"
        if k in ex and ex[k]:
            q_ops.append(str(ex[k]))
    if q_ops:
        labels = ["A", "B", "C", "D", "E"]
        return [(labels[i], txt) for i, txt in enumerate(q_ops)]

    # 3) option1..option5
    ops = []
    for i in range(1, 6):
        k = f"option{i}"
        if k in ex and ex[k]:
            ops.append(str(ex[k]))
    if ops:
        labels = ["A", "B", "C", "D", "E"]
        return [(labels[i], txt) for i, txt in enumerate(ops)]

    raise KeyError(f"Could not find choices. Available keys: {list(ex.keys())}")


def _get_gold_label(ex: Dict) -> Optional[str]:
    for k in ["label", "answerKey", "answer", "gold", "correct_answer"]:
        if k in ex and ex[k] is not None and ex[k] != "":
            return str(ex[k]).strip()
    return None


def _get_explanation(ex: Dict) -> Optional[str]:
    for k in ["explanation", "rationale", "justification"]:
        if k in ex and ex[k]:
            return str(ex[k]).strip()

    for k in ["explanations", "rationales"]:
        if k in ex and ex[k]:
            v = ex[k]
            if isinstance(v, list) and len(v) > 0:
                return str(v[0]).strip()

    return None


def _format_query(question: str, choices: List[Tuple[str, str]]) -> str:
    choices_text = "\n".join([f"{lab}. {txt}" for lab, txt in choices])
    return (
        "Explainable Commonsense QA (ECQA)\n"
        f"Question: {question}\n"
        "Choices:\n"
        f"{choices_text}\n"
        "Task: Choose the best answer AND provide a clear causal explanation."
    )


def _load_ecqa_hf(split: str):
    """
    ECQA is not always available as plain 'ecqa'.
    Common HF dataset IDs include:
      - tasksource/ecqa
      - yangdong/ecqa
    We'll try these in order.
    """
    candidates = ["tasksource/ecqa", "yangdong/ecqa"]
    last_err = None
    for name in candidates:
        try:
            return load_dataset(name, split=split), name
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Could not load ECQA from any of: {candidates}. Last error: {last_err}")


def load_ecqa(split: str = "train") -> List[Dict]:
    """
    Returns unified records:
      {id, query, gold_answer, gold_explanation}
    """
    ds, used_name = _load_ecqa_hf(split)

    records: List[Dict] = []
    for i, ex in enumerate(ds):
        question = _get_question(ex)
        choices = _get_choices(ex)
        gold = _get_gold_label(ex)
        expl = _get_explanation(ex)

        ex_id = None
        for k in ["id", "idx", "question_id"]:
            if k in ex and ex[k] is not None and ex[k] != "":
                ex_id = str(ex[k])
                break
        if ex_id is None:
            ex_id = f"{split}-{i}"
        else:
            ex_id = f"{split}-{ex_id}"

        records.append(
            {
                "id": ex_id,
                "query": _format_query(question, choices),
                "gold_answer": gold if gold is not None else "",
                "gold_explanation": expl,
                "_source_dataset": used_name,
            }
        )

    return records