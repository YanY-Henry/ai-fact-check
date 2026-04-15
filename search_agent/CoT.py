import logging
from typing import Optional
try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - optional dependency
    OpenAI = None

from grounded_numbers.runtime import require_env_var

# Constants
MODEL_NAME = "gpt-4o"


def parse_query(natural_query: str) -> Optional[str]:
    """
    Rewrite a natural language query into a clear, specific, formal search question.

    Args:
        natural_query: A free-form user input string.

    Returns:
        A rewritten, standardized query as a single question, or None if failed.
    """
    if OpenAI is None:
        raise RuntimeError("openai is not installed.")

    client = OpenAI(api_key=require_env_var("OPENAI_API_KEY", "query rewriting"))

    prompt = f"""
You are a smart query rewriting assistant.

Your job is to rewrite natural language user queries into clear, specific, and standardized search questions.

Guidelines:
- Focus on what the user truly wants to know.
- Rewrite the input as a single, clear question in formal English.
- Remove vague words or filler phrases.
- Preserve all relevant details (e.g., time, place, topic).
- Return only the rewritten query as a proper question (ending with a '?').
- Do not include any explanation or extra output.

Now process this query:
"{natural_query}"
""".strip()

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )

        reply = response.choices[0].message.content.strip()
        # Remove surrounding quotes, if any
        cleaned_reply = reply.strip('"').strip()

        return cleaned_reply

    except Exception as e:
        logging.warning(f"[Error] Failed to parse query: {e}")
        return None


if __name__ == "__main__":
    user_input = input("Enter a natural language query: ").strip()
    parsed_query = parse_query(user_input)

    if parsed_query:
        logging.info(f"\nParsed query:\n{parsed_query}")
    else:
        logging.warning("\nFailed to parse query into a proper question.")
