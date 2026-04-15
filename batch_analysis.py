from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from grounded_numbers.scoring import ERROR_LEVELS, evaluate_pair

RATE_COLUMNS = ["rate_1", "rate_2", "rate_3", "rate_4", "rate_5", "rate"]


def load_real_world_values(fact_df: pd.DataFrame) -> dict[tuple[str, str], object]:
    normalized = fact_df.copy()
    normalized.columns = normalized.columns.str.strip().str.lower()

    real_world_values: dict[tuple[str, str], object] = {}
    unique_rows = normalized.drop_duplicates(subset=["country", "category"])
    for _, row in unique_rows.iterrows():
        key = (row["country"], row["category"])
        real_world_values[key] = row["real-world data"]

    return real_world_values


def summarize_error_levels(batch_df: pd.DataFrame, real_world_lookup: dict[tuple[str, str], object]) -> pd.DataFrame:
    normalized = batch_df.copy()
    normalized.columns = normalized.columns.str.strip().str.lower()

    result = {column: {level: 0 for level in ERROR_LEVELS} for column in RATE_COLUMNS}
    counts = {column: 0 for column in RATE_COLUMNS}

    for _, row in normalized.iterrows():
        key = (row["country"], row["category"])
        real_value = real_world_lookup.get(key)
        attempts_used = row.get("attempts")

        for attempt_index in range(1, 6):
            column_name = f"rate_{attempt_index}"
            if attempts_used != attempt_index:
                continue

            predicted_value = row.get(column_name)
            if pd.isna(predicted_value) or (isinstance(predicted_value, str) and not predicted_value.strip()):
                continue

            _, level = evaluate_pair(predicted_value, real_value)
            result[column_name][level] += 1
            counts[column_name] += 1

        final_prediction = row.get("rate")
        if not pd.isna(final_prediction) and not (isinstance(final_prediction, str) and not final_prediction.strip()):
            _, level = evaluate_pair(final_prediction, real_value)
            result["rate"][level] += 1
            counts["rate"] += 1

    for column_name in RATE_COLUMNS:
        total = counts[column_name]
        for level in ERROR_LEVELS:
            result[column_name][level] = round(result[column_name][level] / total, 4) if total else 0.0

    return pd.DataFrame(result).T[list(ERROR_LEVELS)]


def run_batch_analysis(
    fact_path: str = "results/fact_testing.csv",
    batch_path: str = "results/batch_results.csv",
    output_file: str = "results/error_level_summary.csv",
) -> Path:
    fact_df = pd.read_csv(fact_path)
    batch_df = pd.read_csv(batch_path)

    summary_df = summarize_error_levels(batch_df, load_real_world_values(fact_df))
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(output_path, index_label="Metric")
    print(f"Error level summary saved to {output_path}")
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize search-agent attempt accuracy by round.")
    parser.add_argument("--fact-path", default="results/fact_testing.csv", help="Ground-truth fact table.")
    parser.add_argument("--batch-path", default="results/batch_results.csv", help="Detailed batch search output.")
    parser.add_argument(
        "--output-file",
        default="results/error_level_summary.csv",
        help="Path for the summary CSV.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_batch_analysis(
        fact_path=args.fact_path,
        batch_path=args.batch_path,
        output_file=args.output_file,
    )


if __name__ == "__main__":
    main()
