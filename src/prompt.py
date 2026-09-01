from typing import List, Tuple

def build_c2p_input_prompt(
    user_query: str,
    retrieved_knowledge: List[Tuple[str, float]],
) -> str:
    knowledge_text = "\n".join(
        [f"- {text}" for (text, _) in retrieved_knowledge]
    ) or "- (no external knowledge retrieved)"

    prompt = f"""
You are an expert assistant for causal reasoning and explanation.

Your goal:
Answer the user query with detailed causal reasoning.

Grounding requirement (critical):
- You may present claims as facts only when supported by the user-provided context or Retrieved Knowledge.
- If another cause is plausible but unsupported by either source, label it exactly as:
  "Hypothesis (not supported by retrieved knowledge): ..."

Reasoning guidance (use internally):
- Identify variables/events.
- Explain cause → effect chain using retrieved knowledge.
- Consider confounders/alternatives (as hypotheses if not supported).
- Include an intervention or counterfactual.

Retrieved Knowledge:
{knowledge_text}

User Query:
{user_query}

Output format (mandatory):
- Put the concise answer on the first line exactly as: "Final answer: <answer>"
- Then provide the detailed causal explanation in natural language.
""".strip()

    return prompt
