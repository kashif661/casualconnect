import os
import sys
from dataclasses import dataclass

import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# --- Make project root importable ---
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

TRAIN_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "train.jsonl")
VAL_PATH   = os.path.join(PROJECT_ROOT, "data", "processed", "val.jsonl")
OUT_DIR    = os.path.join(PROJECT_ROOT, "outputs", "qwen_lora")


@dataclass
class Config:
    model_name: str = "Qwen/Qwen2.5-7B-Instruct"

    # sequence
    max_seq_len: int = 2048

    # training
    num_train_epochs: int = 1
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0

    # logging/eval/save
    eval_steps: int = 200
    save_steps: int = 200
    logging_steps: int = 25

    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05


def build_chat_text(tokenizer, prompt: str, response: str) -> str:
    """
    Convert (prompt, response) into a single chat-formatted training string.
    """
    if not response:
        response = "Final answer: (unknown)"

    messages = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": response},
    ]
    # add_generation_prompt=False -> we include assistant answer in training text
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )


def main():
    cfg = Config()
    os.makedirs(OUT_DIR, exist_ok=True)

    # --- Load datasets (jsonl) ---
    ds_train = load_dataset("json", data_files=TRAIN_PATH, split="train")
    ds_val   = load_dataset("json", data_files=VAL_PATH, split="train")

    # --- Tokenizer ---
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # --- Model (4bit) ---
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        device_map="auto",
        load_in_4bit=True,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    )
    model.config.use_cache = False

    # Prep model for k-bit training then add LoRA
    model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)

    # --- Tokenize ---
    def preprocess(ex):
        text = build_chat_text(tokenizer, ex["prompt"], ex["response"])
        out = tokenizer(
            text,
            truncation=True,
            max_length=cfg.max_seq_len,
        )
        # Causal LM labels = input_ids
        out["labels"] = out["input_ids"].copy()
        return out

    keep_cols = ["prompt", "response"]
    ds_train = ds_train.map(preprocess, remove_columns=keep_cols)
    ds_val   = ds_val.map(preprocess, remove_columns=keep_cols)

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    # --- Training args (transformers-version compatible) ---
    common = dict(
        output_dir=OUT_DIR,
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        warmup_ratio=cfg.warmup_ratio,
        weight_decay=cfg.weight_decay,
        logging_steps=cfg.logging_steps,
        save_strategy="steps",
        save_steps=cfg.save_steps,
        save_total_limit=2,
        report_to="none",
        fp16=False,
        bf16=torch.cuda.is_available(),
    )

    # Try eval strategies with backward compatibility
    try:
        args = TrainingArguments(
            **common,
            evaluation_strategy="steps",
            eval_steps=cfg.eval_steps,
        )
    except TypeError:
        try:
            args = TrainingArguments(
                **common,
                eval_strategy="steps",
                eval_steps=cfg.eval_steps,
            )
        except TypeError:
            args = TrainingArguments(**common)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds_train,
        eval_dataset=ds_val,
        data_collator=collator,
        tokenizer=tokenizer,
    )

    trainer.train()

    # Save adapter + tokenizer
    save_path = os.path.join(OUT_DIR, "adapter")
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)

    print("\nTraining complete. Saved adapter to:")
    print(save_path)


if __name__ == "__main__":
    main()
