import logging
from typing import Dict, List, Tuple
try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - optional dependency
    OpenAI = None

from grounded_numbers.runtime import require_env_var

try:
    from .fetch_url import rag_evaluate_judgment
except ImportError:  # pragma: no cover - direct script execution fallback
    from fetch_url import rag_evaluate_judgment

client = (
    OpenAI(api_key=require_env_var("OPENAI_API_KEY", "search result validation"))
    if OpenAI is not None
    else None
)


def evaluate_judgment(query_natural: str, query_parsed: str, content: str) -> Tuple[str, str]:
    """
    LLM-1: Evaluate whether the result matches the user's query.

    Returns:
        Tuple of (judgment: "yes"/"no", explanation)
    """
    prompt = f"""
The user originally asked:
"{query_natural}"

After parsing, the system used this query:
"{query_parsed}"

It then received this result:
\"\"\"
{content}
\"\"\"

Please answer:

Explanation: <reason>
Judgment: <Yes or No>
""".strip()

    if client is None:
        raise RuntimeError("openai is not installed.")

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )

    reply = response.choices[0].message.content.strip()
    logging.info("\n[Judgment Evaluation]:\n" + reply)

    judgment = ""
    explanation = ""

    for line in reply.splitlines():
        key, _, value = line.partition(":")
        key = key.strip().lower()
        value = value.strip()

        if key == "judgment":
            judgment = value.lower()
        elif key == "explanation":
            explanation = value

    return judgment, explanation


def extract_final_answer(query_parsed: str, content: str) -> str:
    """
    LLM-2: Extract the final answer from the content.
    """
    prompt = f"""
The user asked:
"{query_parsed}"

Here is the search result:
\"\"\"
{content}
\"\"\"

Extract the best possible direct answer in 1 sentence.
Final Answer: <...>
""".strip()

    if client is None:
        raise RuntimeError("openai is not installed.")

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )

    reply = response.choices[0].message.content.strip()
    logging.info("\n[Answer Extraction]:\n" + reply)

    for line in reply.splitlines():
        if line.lower().startswith("final answer:"):
            return line.partition(":")[2].strip()

    return ""


def rewrite_query(query_natural: str, query_parsed: str, content: str, explanation: str) -> str:
    """
    LLM-3: Generate a better query if current one failed.
    """
    prompt = f"""
The user originally asked:
"{query_natural}"

The system used this query:
"{query_parsed}"

But the result did not satisfy the user's intent:
\"\"\"
{content}
\"\"\"

Because:
\"\"\"
{explanation}
\"\"\"

Please rewrite the query to better reflect the user's intent.
Rewritten Query: <...>
""".strip()

    if client is None:
        raise RuntimeError("openai is not installed.")

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )

    reply = response.choices[0].message.content.strip()
    logging.info("\n[Query Rewriting]:\n" + reply)

    for line in reply.splitlines():
        if line.lower().startswith("rewritten query:"):
            return line.partition(":")[2].strip()

    return query_parsed  # fallback


def judge_result_against_query(
#     query_natural: str,
#     query_parsed: str,
#     content: str,
#     sources: List[Dict[str, str]]
# ) -> Tuple[bool, str, str]:

    query_natural: str,
    query_parsed: str,
    content: str,
    sources: List[Dict[str, str]]
) -> Tuple[bool, str, str, str]:
    """
    Top-level controller combining LLM-1, LLM-2, and LLM-3 to evaluate and refine results.
    """
    # judgment, explanation = evaluate_judgment(query_natural, query_parsed, content)
    judgment, explanation = rag_evaluate_judgment(query_natural, query_parsed, content, sources)

    if judgment == "yes":
        final_answer = extract_final_answer(query_parsed, content)
        # return True, query_parsed, final_answer
        return True, query_parsed, final_answer, explanation
    else:
        new_query = rewrite_query(query_natural, query_parsed, content, explanation)
        # return False, new_query, ""
        return False, new_query, "", explanation
