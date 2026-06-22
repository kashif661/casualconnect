import os
import sys
import json

# --- Make project root importable so "import src" works ---
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.knowledge import build_index, retrieve
from src.prompt import build_c2p_input_prompt
from src.model_qwen import load_qwen, qwen_generate


def load_kb():
    meta_path = os.path.join(PROJECT_ROOT, "data", "knowledge_index.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    # Rebuild FAISS index from texts (simple and reliable)
    kb = build_index(meta["texts"], model_name=meta["model_name"])
    return kb


def main():
    kb = load_kb()

    # Load generator model
    gen = load_qwen(model_name="Qwen/Qwen2.5-7B-Instruct", load_in_4bit=False)


    # Try any causal question you like here
    user_query = (
        "Explain why a car might not start on a cold morning. "
        "Be detailed, include confounders/alternatives, and include a counterfactual."
    )

    # Retrieve knowledge
    retrieved = retrieve(kb, user_query, top_k=5)

    # Build C²P prompt (inject retrieved knowledge)
    prompt = build_c2p_input_prompt(user_query, retrieved)


    print("\n================= RETRIEVED KNOWLEDGE =================")
    for i, (t, s) in enumerate(retrieved, 1):
        print(f"{i}. {t}  (score={s:.3f})")

    print("\n================= C2P PROMPT (TRUNCATED) ==============")
    print(prompt[:800] + ("\n... [truncated] ..." if len(prompt) > 800 else ""))

    # Generate structured explanation
    print("\n================= MODEL OUTPUT =========================")
    out = qwen_generate(gen, prompt, max_new_tokens=600)

    print(out)


if __name__ == "__main__":
    main()
