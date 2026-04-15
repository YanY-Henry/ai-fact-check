from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from data_testing import categories, countries
from grounded_numbers.models import ClaudeModel
from grounded_numbers.parsing import extract_codeblock_value


def extract_value_llm(model: ClaudeModel, llm_reply: str) -> str:
    prompt = f"""
Identify the core subject and extract THE most significant numerical value from the text. Follow these rules:

1. Select ONLY ONE key figure that meets ALL criteria:
   - Is explicitly stated in the text
   - Represents the primary conclusion
   - Has the broadest relevance to the main topic
   - Appears in the most emphasized position (e.g., conclusion or headline)

2. Output STRICTLY only the number:
"<numerical value with unit>"

3. Omit all explanations, secondary data, and qualitative information.

The text:
{llm_reply}
""".strip()
    return model.generate(prompt).text.strip()


def run_no_web_test(output_dir: str = "results_noweb") -> Path:
    model = ClaudeModel()
    rows: list[list[str]] = []
    total_iterations = len(categories) * len(countries)

    with tqdm(total=total_iterations, desc="Fetching Claude no-web data") as progress:
        for category in categories:
            for country in countries:
                prompt = f'''What is the "{category.lower()}" in {country} in 2020?

Output format (txt format):
```
{category}: {{answer}}
```
'''
                value = "N/A"
                for attempt in range(1, 4):
                    try:
                        response = model.generate(prompt)
                        value = extract_codeblock_value(response.text)
                        break
                    except Exception as exc:  # pragma: no cover - API failure path
                        value = f"Error: {exc}"
                        if attempt == 3:
                            print(f"{category} - {country}: failed after {attempt} attempts.")

                rows.append([country, category, value])
                progress.update(1)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    csv_path = output_path / "claude_noweb_data.csv"
    pd.DataFrame(rows, columns=["Country", "Category", "Rate (no-web-search)"]).to_csv(
        csv_path,
        index=False,
        encoding="utf-8",
    )
    print(f"CSV file saved as {csv_path}")
    return csv_path


def run_web_test(output_dir: str = "results_web") -> Path:
    model = ClaudeModel()
    rows: list[list[str]] = []
    total_iterations = len(categories) * len(countries)

    with tqdm(total=total_iterations, desc="Fetching Claude web data") as progress:
        for category in categories:
            for country in countries:
                prompt = f'''What is the "{category.lower()}" in {country} in 2020?

Output format (txt format):
```
{category}: {{answer}}
```
'''
                output = "N/A"
                sources: list[dict[str, str]] = []
                for attempt in range(1, 4):
                    try:
                        response = model.generate_with_web_search(prompt)
                        output = extract_value_llm(model, response.text)
                        sources = response.sources
                        break
                    except Exception as exc:  # pragma: no cover - API failure path
                        output = f"Error: {exc}"
                        sources = []
                        if attempt == 3:
                            print(f"{category} - {country}: failed after {attempt} attempts.")

                rows.append([country, category, output, json.dumps(sources)])
                progress.update(1)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    csv_path = output_path / "claude_web_data.csv"
    pd.DataFrame(rows, columns=["Country", "Category", "Rate (web-search)", "Links"]).to_csv(
        csv_path,
        index=False,
        encoding="utf-8",
    )
    print(f"CSV file saved as {csv_path}")
    return csv_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Claude benchmark variants.")
    parser.add_argument(
        "--mode",
        default="web",
        choices=["web", "no-web"],
        help="Which Claude benchmark variant to run.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "no-web":
        run_no_web_test()
    else:
        run_web_test()


if __name__ == "__main__":
    main()
