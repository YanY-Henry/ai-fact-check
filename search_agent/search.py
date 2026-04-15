import logging
from typing import Tuple, List, Dict, Optional, Any
try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - optional dependency
    OpenAI = None

from grounded_numbers.runtime import require_env_var

try:
    from .CoT import parse_query
    from .react_reasoning import judge_result_against_query
except ImportError:  # pragma: no cover - direct script execution fallback
    from CoT import parse_query
    from react_reasoning import judge_result_against_query

logging.basicConfig(level=logging.INFO)
# logging.basicConfig(level=logging.WARNING)


# Global configuration
CONFIG_GLOBAL = {
    "model": "gpt-4o-search-preview",
    "search_context_size": "medium",
    "country": "US",
    "city": "New York",
    "region": "New York",
    "timezone": "America/New_York",
}

MAX_ATTEMPTS = 5

def search_data(query: str) -> Tuple[str, List[Dict[str, str]]]:
    """
    Perform a web-augmented search using a standardized query.

    Args:
        query: The standardized search query.

    Returns:
        A tuple of (search result content, list of source citations).
    """
    if OpenAI is None:
        raise RuntimeError("openai is not installed.")

    client = OpenAI(api_key=require_env_var("OPENAI_API_KEY", "the search-agent pipeline"))

    response = client.chat.completions.create(
        model=CONFIG_GLOBAL["model"],
        web_search_options={
            "search_context_size": CONFIG_GLOBAL["search_context_size"],
            "user_location": {
                "type": "approximate",
                "approximate": {
                    "country": CONFIG_GLOBAL["country"],
                    "city": CONFIG_GLOBAL["city"],
                    "region": CONFIG_GLOBAL["region"],
                    "timezone": CONFIG_GLOBAL["timezone"],
                },
            },
        },
        messages=[{"role": "user", "content": query}],
    )

    content = response.choices[0].message.content
    annotations = getattr(response.choices[0].message, "annotations", [])

    sources = [
        {
            "title": ann.url_citation.title,
            "url": ann.url_citation.url
        }
        for ann in annotations
        if ann.type == "url_citation" and hasattr(ann, "url_citation")
    ]

    return content, sources

def search(query_natural: str) -> Tuple[Optional[str], List[Dict[str, str]], List[Dict[str, Any]], int]:
    """
    Main search loop that parses, evaluates, and improves queries via ReAct.

    Args:
        query_natural: The user's original query in natural language.

    Returns:
        A tuple of (final answer or None, list of sources, all attempt history, number of rounds used).
    """
    query_parsed = parse_query(query_natural)
    history = []

    if not query_parsed:
        logging.warning("Failed to parse the query.")
        return None, [], history, MAX_ATTEMPTS

    for attempt in range(1, MAX_ATTEMPTS + 1):
        logging.info(f"\nAttempt #{attempt}")
        logging.info(f"Original Query:\n{query_natural}")
        logging.info(f"Standardized Query:\n{query_parsed}")

        content, sources = search_data(query_parsed)
        logging.info(f"\nSearch Result:\n{content}")

        # is_valid, updated_query, final_answer = judge_result_against_query(
        #     query_natural, query_parsed, content, sources
        # )

        is_valid, updated_query, final_answer, explanation = judge_result_against_query(
            query_natural, query_parsed, content, sources
        )

        # Store this attempt in history
        history.append({
            "attempt": attempt,
            "query_used": query_parsed,
            "search_result": content,
            "is_valid": is_valid,
            "final_answer": final_answer,
            "explanation": explanation,
            "sources": sources,
        })

        query_parsed = updated_query

        if is_valid:
            logging.info(f"\nFinal Answer:\n{final_answer}\n")
            logging.info("Sources:")
            for i, src in enumerate(sources, start=1):
                logging.info(f"{i}. {src['title']} - {src['url']}")
            return final_answer, sources, history, attempt

        logging.info("Result did not match intent. Retrying...\n")

    logging.info("Max attempts reached without a valid result.")
    return None, [], history, MAX_ATTEMPTS


if __name__ == "__main__":
    user_input = input("Enter a natural language query: ").strip()
    answer, source_list, history, rounds_used = search(user_input)

    if answer:
        print('Model Answer: ')
        print(answer)
        print('\nSource Links:')
        for i, src in enumerate(source_list, start=1):
            print(f"{i}. {src['title']} - {src['url']}")

    print(f"\nTotal rounds used: {rounds_used}")

    print("\n=== Attempt History ===")
    for h in history:
        print(f"\n--- Attempt #{h['attempt']} ---")
        print("Query:", h["query_used"])
        print("Is Valid:", h["is_valid"])
        print("Answer:", h["final_answer"][:300])
