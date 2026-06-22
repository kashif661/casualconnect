import os
import sys
import json
import torch

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# --- Make project root importable so "import src" works ---
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.knowledge import build_index, retrieve
from src.prompt import build_c2p_input_prompt


BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
ADAPTER_DIR = os.path.join(PROJECT_ROOT, "outputs", "qwen_lora", "adapter")


def load_kb():
    meta_path = os.path.join(PROJECT_ROOT, "data", "knowledge_index.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    kb = build_index(meta["texts"], model_name=meta["model_name"])
    return kb


def build_messages(user_prompt: str):
    # system message is optional; keep it short to avoid fighting your C2P prompt text
    return [
        {"role": "user", "content": user_prompt},
    ]


@torch.no_grad()
def generate_qwen(model, tokenizer, user_prompt: str, max_new_tokens: int = 500) -> str:
    messages = build_messages(user_prompt)

    input_ids = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
    )

    # Ensure pad token exists
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    input_ids = input_ids.to(model.device)
    attention_mask = (input_ids != tokenizer.pad_token_id).long()

    output_ids = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        repetition_penalty=1.05,
        no_repeat_ngram_size=4,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    gen_ids = output_ids[0][input_ids.shape[-1]:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def load_base_model_and_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        device_map="auto",
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    )
    model.eval()
    return model, tokenizer


def load_lora_model(base_model, adapter_dir: str):
    # Attach LoRA adapter weights on top of the base model
    lora_model = PeftModel.from_pretrained(base_model, adapter_dir)
    lora_model.eval()
    return lora_model


def main():
    kb = load_kb()

    # Change your question here anytime
    user_query = (
        "Explain why a car might not start on a cold morning. "
        "Be detailed, include confounders/alternatives, and include a counterfactual."
    )

    # Retrieve knowledge for G²
    retrieved = retrieve(kb, user_query, top_k=5)

    print("\n================= RETRIEVED KNOWLEDGE =================")
    for i, (t, s) in enumerate(retrieved, 1):
        print(f"{i}. {t}  (score={s:.3f})")

    # Build C²P structured INPUT
    prompt = build_c2p_input_prompt(user_query, retrieved)

    print("\n================= C2P PROMPT (TRUNCATED) ==============")
    print(prompt[:800] + ("\n... [truncated] ..." if len(prompt) > 800 else ""))

    # Load base model
    base_model, tokenizer = load_base_model_and_tokenizer()

    # 1) Base output
    print("\n================= BASE MODEL OUTPUT ====================")
    base_out = generate_qwen(base_model, tokenizer, prompt, max_new_tokens=600)
    print(base_out)

    # 2) LoRA output (your trained model)
    print("\n================= LoRA MODEL OUTPUT ====================")
    print(f"(adapter: {ADAPTER_DIR})")
    lora_model = load_lora_model(base_model, ADAPTER_DIR)
    lora_out = generate_qwen(lora_model, tokenizer, prompt, max_new_tokens=600)
    print(lora_out)


if __name__ == "__main__":
    main()