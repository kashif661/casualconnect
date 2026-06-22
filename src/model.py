import torch
from dataclasses import dataclass
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


@dataclass
class Generator:
    model_name: str
    tokenizer: AutoTokenizer
    model: AutoModelForSeq2SeqLM
    device: str


def load_generator(model_name: str = "t5-base", device: str = "cuda") -> Generator:
    # Fall back to CPU if CUDA not available
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    model.to(device)
    model.eval()

    return Generator(model_name=model_name, tokenizer=tokenizer, model=model, device=device)


@torch.no_grad()
def generate_explanation(
    gen: Generator,
    prompt: str,
    max_new_tokens: int = 256,
    num_beams: int = 2,
) -> str:
    inputs = gen.tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024
    ).to(gen.device)

    output_ids = gen.model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        num_beams=num_beams,
        do_sample=False,
        early_stopping=True
    )

    return gen.tokenizer.decode(output_ids[0], skip_special_tokens=True)
