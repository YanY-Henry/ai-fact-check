from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from grounded_numbers.benchmark import build_prompt, iter_queries
from grounded_numbers.models import GPTNoWebModel, GeminiModel, QwenNoWebModel
from grounded_numbers.parsing import extract_codeblock_value

DEFAULT_MODEL = "gemini"


def create_model(model_name: str):
    factories = {
        "gpt": GPTNoWebModel,
        "qwen": QwenNoWebModel,
        "gemini": GeminiModel,
    }
    try:
        return factories[model_name]()
    except KeyError as exc:
        supported = ", ".join(sorted(factories))
        raise ValueError(f"Unsupported model '{model_name}'. Expected one of: {supported}") from exc


def run_no_web_benchmark(model_name: str = DEFAULT_MODEL, output_dir: str = "results") -> Path:
    model = create_model(model_name)
    rows: list[list[str]] = []
    queries = list(iter_queries())

    with tqdm(total=len(queries), desc=f"Fetching data ({model_name})") as progress:
        for query in queries:
            prompt = build_prompt(query, include_sources=False)
            value = "N/A"

            for attempt in range(1, 4):
                try:
                    response = model.generate(prompt)
                    value = extract_codeblock_value(response.text)
                    break
                except Exception as exc:  # pragma: no cover - network/API failure path
                    value = f"Error: {exc}"
                    if attempt == 3:
                        print(f"{query.category} - {query.country}: failed after {attempt} attempts.")

            rows.append([query.country, query.category, value])
            progress.update(1)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    csv_path = output_path / f"{model_name}_noweb_data.csv"

    pd.DataFrame(rows, columns=["Country", "Category", "Rate (no-web-search)"]).to_csv(
        csv_path,
        index=False,
        encoding="utf-8",
    )

    print(f"CSV file saved as {csv_path}")
    return csv_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the no-web numeric fact retrieval benchmark.")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        choices=["gemini", "gpt", "qwen"],
        help="Model backend to use.",
    )
    parser.add_argument(
        "--output-dir",
        default="results",
        help="Directory where the CSV output should be written.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_no_web_benchmark(model_name=args.model, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
