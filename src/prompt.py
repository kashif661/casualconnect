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
- You may ONLY present claims as facts if they are supported by the Retrieved Knowledge below.
- If you think another cause is plausible but NOT in Retrieved Knowledge, you MUST label it exactly as:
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

Write a detailed answer in natural language.
""".strip()

    return prompt
