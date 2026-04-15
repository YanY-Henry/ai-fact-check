from __future__ import annotations

import argparse
import csv
import time
import traceback
from pathlib import Path

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - optional dependency
    OpenAI = None

from data_testing import categories, countries
from grounded_numbers.runtime import require_env_var

try:
    from .search import search
except ImportError:  # pragma: no cover - direct script execution fallback
    from search import search

MAX_ATTEMPTS = 5


def extract_rate(client: OpenAI, final_answer: str) -> str:
    prompt = f"""
Extract the main numerical statistic that answers the question in the following text. This may include a percentage, rate, income, age, or other measurement. Retain only this key statistic and its unit, and exclude all explanatory or unrelated numbers. Return "N/A" if no relevant numeric information is available.

Text:
{final_answer}

Answer:
""".strip()

    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        return response.choices[0].message.content.strip()
    except Exception as exc:  # pragma: no cover - API failure path
        print(f"Rate extraction failed: {exc}")
        return "N/A"


def run_batch_search(output_path: str = "results/batch_results_detailed.csv", sleep_seconds: float = 1.0) -> Path:
    if OpenAI is None:
        raise RuntimeError("openai is not installed.")

    client = OpenAI(api_key=require_env_var("OPENAI_API_KEY", "batch search evaluation"))
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    header = ["Country", "Category", "Attempts"]
    for index in range(1, MAX_ATTEMPTS + 1):
        header.extend([f"Answer_{index}", f"Source_{index}"])
    header.extend(["Final_Answer", "Final_Sources"])
    for index in range(1, MAX_ATTEMPTS + 1):
        header.append(f"Rate_{index}")
    header.append("Rate")

    with output_file.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)

        for category in categories:
            for country in countries:
                prompt = f"What is the {category.lower()} in {country} in 2020?"
                print(f"\nRunning: {country} - {category}")

                try:
                    final_answer, sources, history, attempts_used = search(prompt)
                except Exception as exc:  # pragma: no cover - upstream search failure
                    print(f"Search failed for {country} - {category}: {exc}")
                    traceback.print_exc()
                    final_answer, sources, history, attempts_used = None, [], [], MAX_ATTEMPTS

                print(f"Used {attempts_used} attempts. Success: {'Yes' if final_answer else 'No'}")

                answers: list[str] = []
                sources_list: list[str] = []
                rate_list: list[str] = []

                for index in range(MAX_ATTEMPTS):
                    if index < len(history):
                        attempt = history[index]
                        answer_text = attempt.get("search_result", "N/A").strip() or "N/A"
                        source_urls = attempt.get("sources", [])
                        source_text = "; ".join(source.get("url", "") for source in source_urls) or "N/A"
                        rate_value = extract_rate(client, answer_text)
                    else:
                        answer_text = ""
                        source_text = ""
                        rate_value = ""

                    answers.append(answer_text)
                    sources_list.append(source_text)
                    rate_list.append(rate_value)

                final_text = final_answer.strip() if final_answer and final_answer.strip() else "N/A"
                final_sources = "; ".join(source.get("url", "") for source in sources) or "N/A"
                final_rate = extract_rate(client, final_text)

                row = [country, category, attempts_used]
                for index in range(MAX_ATTEMPTS):
                    row.extend([answers[index], sources_list[index]])
                row.extend([final_text, final_sources])
                row.extend(rate_list)
                row.append(final_rate)
                writer.writerow(row)

                if sleep_seconds > 0:
                    time.sleep(sleep_seconds)

    return output_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the agentic search benchmark in batch mode.")
    parser.add_argument(
        "--output-path",
        default="results/batch_results_detailed.csv",
        help="CSV file for detailed attempt histories.",
    )
    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=1.0,
        help="Delay between queries to reduce API burstiness.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_file = run_batch_search(output_path=args.output_path, sleep_seconds=args.sleep_seconds)
    print(f"Saved detailed batch search results to {output_file}")


if __name__ == "__main__":
    main()
