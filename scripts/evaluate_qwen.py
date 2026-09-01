#!/usr/bin/env python3
from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List

import torch
import peft
import transformers
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import extract_prediction, normalize_label, summarize_predictions


VALID_LABEL_TEXT = {
    "copa": "choice1 or choice2",
    "ecqa": "A, B, C, D, or E",
    "cladder": "yes or no",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Qwen on prepared validation data")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--adapter", type=Path, help="LoRA adapter directory; omit for base model")
    parser.add_argument(
        "--data", type=Path, default=PROJECT_ROOT / "data" / "processed" / "val.jsonl"
    )
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "latest")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-input-tokens", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument(
        "--max-per-dataset",
        type=int,
        default=None,
        help="Deterministic per-dataset cap for a quick smoke evaluation",
    )
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def read_jsonl(path: Path) -> List[Dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def select_rows(rows: Iterable[Dict], maximum: int | None, seed: int) -> List[Dict]:
    grouped: Dict[str, List[Dict]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("dataset"))].append(row)
    rng = random.Random(seed)
    selected: List[Dict] = []
    for dataset in sorted(grouped):
        candidates = grouped[dataset]
        rng.shuffle(candidates)
        selected.extend(candidates if maximum is None else candidates[:maximum])
    return selected


def batched(rows: List[Dict], batch_size: int):
    for start in range(0, len(rows), batch_size):
        yield rows[start : start + batch_size]


def load_model(args: argparse.Namespace):
    if not torch.cuda.is_available():
        raise RuntimeError("Evaluation of Qwen 7B requires a CUDA GPU")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    kwargs = {"device_map": "auto", "dtype": dtype}
    if not args.no_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    if args.adapter:
        if not args.adapter.exists():
            raise FileNotFoundError(f"Adapter directory not found: {args.adapter}")
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    model.generation_config.do_sample = False
    return model


def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    rows = select_rows(read_jsonl(args.data), args.max_per_dataset, args.seed)
    if not rows:
        raise ValueError(f"No validation rows found in {args.data}")
    for row in rows:
        dataset = str(row.get("dataset"))
        gold = normalize_label(dataset, row.get("gold_answer"))
        if gold is None:
            raise ValueError(f"Invalid gold label for {dataset}/{row.get('id')}")
        row["gold_answer"] = gold

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = load_model(args)

    predictions: List[Dict] = []
    for batch_index, batch in enumerate(batched(rows, args.batch_size), start=1):
        rendered = [
            tokenizer.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": (
                            row["prompt"]
                            + "\n\nEvaluation requirement: The first line must be exactly "
                            + "'Final answer: <label>'. Valid labels for this task are: "
                            + VALID_LABEL_TEXT[row["dataset"]]
                            + ". Put the explanation only after that first line."
                        ),
                    }
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for row in batch
        ]
        inputs = tokenizer(
            rendered,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_input_tokens,
            add_special_tokens=False,
        ).to(model.device)
        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        generated = output_ids[:, inputs["input_ids"].shape[1] :]
        texts = tokenizer.batch_decode(generated, skip_special_tokens=True)

        for row, text in zip(batch, texts):
            prediction = extract_prediction(row["dataset"], text)
            predictions.append(
                {
                    "dataset": row["dataset"],
                    "id": row["id"],
                    "gold_answer": row["gold_answer"],
                    "prediction": prediction,
                    "correct": prediction == row["gold_answer"],
                    "output": text.strip(),
                }
            )
        print(f"Evaluated {len(predictions)}/{len(rows)} examples (batch {batch_index})")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = args.output_dir / "predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8") as stream:
        for row in predictions:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    metrics = {
        "evaluated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model": args.model,
        "adapter": str(args.adapter) if args.adapter else None,
        "seed": args.seed,
        "data": str(args.data),
        "max_per_dataset": args.max_per_dataset,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "git_commit": git_commit(),
        },
        "metrics": summarize_predictions(predictions),
    }
    metrics_path = args.output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Saved predictions to {predictions_path}")
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
