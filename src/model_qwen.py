import torch
from dataclasses import dataclass
from transformers import AutoTokenizer, AutoModelForCausalLM


@dataclass
class QwenGenerator:
    model_name: str
    tokenizer: AutoTokenizer
    model: AutoModelForCausalLM


def load_qwen(
    model_name: str = "Qwen/Qwen2.5-7B-Instruct",
    load_in_4bit: bool = False,
) -> QwenGenerator:
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    kwargs = dict(
        device_map="auto",
        dtype="auto",
    )
    if load_in_4bit:
        kwargs["load_in_4bit"] = True

    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    model.eval()
    return QwenGenerator(model_name=model_name, tokenizer=tokenizer, model=model)


@torch.no_grad()
def qwen_generate(
    gen: QwenGenerator,
    user_prompt: str,
    max_new_tokens: int = 600,
) -> str:
    messages = [
        {
            "role": "system",
            "content": (
                "You are a causal reasoning assistant. Be detailed, accurate, and grounded "
                "in the provided knowledge."
            ),
        },
        {"role": "user", "content": user_prompt},
    ]

    input_ids = gen.tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
    )

    # Ensure pad token exists (prevents attention_mask warnings in some setups)
    if gen.tokenizer.pad_token_id is None:
        gen.tokenizer.pad_token = gen.tokenizer.eos_token

    input_ids = input_ids.to(gen.model.device)
    attention_mask = (input_ids != gen.tokenizer.pad_token_id).long()

    # ✅ Silence "ignored generation flags" coming from the model's generation_config.json
    # (Some Qwen configs include temperature/top_p/top_k defaults even when do_sample=False.)
    gen.model.generation_config.temperature = None
    gen.model.generation_config.top_p = None
    gen.model.generation_config.top_k = None
    gen.model.generation_config.do_sample = False

    output_ids = gen.model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        repetition_penalty=1.05,
        no_repeat_ngram_size=4,
        pad_token_id=gen.tokenizer.pad_token_id,
        eos_token_id=gen.tokenizer.eos_token_id,
    )

    gen_ids = output_ids[0][input_ids.shape[-1] :]
    return gen.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
