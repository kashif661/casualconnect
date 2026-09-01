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
    DataCollatorForSeq2Seq,
    set_seed,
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


def build_supervised_features(tokenizer, prompt: str, response: str, max_length: int):
    """Tokenize a chat example and compute loss on the response only."""
    if not response or not response.strip():
        raise ValueError("Training examples must have a non-empty response")

    prompt_messages = [{"role": "user", "content": prompt}]
    full_messages = prompt_messages + [{"role": "assistant", "content": response}]
    prompt_text = tokenizer.apply_chat_template(
        prompt_messages, tokenize=False, add_generation_prompt=True
    )
    full_text = tokenizer.apply_chat_template(
        full_messages, tokenize=False, add_generation_prompt=False
    )
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]

    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError("Chat template prefix mismatch; cannot mask prompt safely")

    response_ids = full_ids[len(prompt_ids) :]
    if not response_ids:
        raise ValueError("Assistant response produced no tokens")

    if len(prompt_ids) + len(response_ids) > max_length:
        # Preserve the instruction head, the query tail, and the final answer.
        response_budget = min(len(response_ids), max_length // 2)
        response_ids = response_ids[-response_budget:]
        prompt_budget = max_length - len(response_ids)
        head = min(256, prompt_budget // 3)
        prompt_ids = prompt_ids[:head] + prompt_ids[-(prompt_budget - head) :]

    input_ids = prompt_ids + response_ids
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": [-100] * len(prompt_ids) + response_ids.copy(),
    }


def main():
    cfg = Config()
    if not torch.cuda.is_available():
        raise RuntimeError("Qwen 7B 4-bit LoRA training requires a CUDA GPU")
    set_seed(42)
    training_dtype = (
        torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    )
    os.makedirs(OUT_DIR, exist_ok=True)

    # --- Load datasets (jsonl) ---
    ds_train = load_dataset("json", data_files=TRAIN_PATH, split="train")
    ds_val   = load_dataset("json", data_files=VAL_PATH, split="train")

    # --- Tokenizer ---
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # --- Model (4bit) ---
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        device_map="auto",
        load_in_4bit=True,
        torch_dtype=training_dtype,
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
        return build_supervised_features(
            tokenizer,
            ex["prompt"],
            ex["response"],
            cfg.max_seq_len,
        )

    ds_train = ds_train.map(preprocess, remove_columns=ds_train.column_names)
    ds_val = ds_val.map(preprocess, remove_columns=ds_val.column_names)

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        label_pad_token_id=-100,
        return_tensors="pt",
    )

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
        fp16=training_dtype == torch.float16,
        bf16=training_dtype == torch.bfloat16,
        seed=42,
        data_seed=42,
        gradient_checkpointing=True,
        save_safetensors=True,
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

    trainer_kwargs = dict(
        model=model,
        args=args,
        train_dataset=ds_train,
        eval_dataset=ds_val,
        data_collator=collator,
    )
    try:
        trainer = Trainer(**trainer_kwargs, processing_class=tokenizer)
    except TypeError:
        trainer = Trainer(**trainer_kwargs, tokenizer=tokenizer)

    trainer.train()

    # Save adapter + tokenizer
    save_path = os.path.join(OUT_DIR, "adapter")
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)

    print("\nTraining complete. Saved adapter to:")
    print(save_path)


if __name__ == "__main__":
    main()
