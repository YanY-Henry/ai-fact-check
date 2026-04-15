from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from grounded_numbers.scoring import ERROR_LEVELS

ERROR_LEVEL_COLUMNS = [
    "Error Level (web vs real)",
    "Error Level (no-web vs web)",
    "Error Level (no-web vs real)",
]

GROUP_ATTRIBUTES = [
    "Model",
    "Country",
    "Population",
    "GDP",
    "Region",
    "Category",
]


def calculate_error_ratios(grouped: pd.core.groupby.DataFrameGroupBy, error_columns: list[str]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for attribute_value, group_df in grouped:
        row: dict[str, object] = {"Group": attribute_value}
        total_count = len(group_df)

        for error_column in error_columns:
            counts = group_df[error_column].value_counts().to_dict()
            prefix = error_column[13:-1].replace(" vs ", "/")

            for grade in ERROR_LEVELS:
                row[f"{prefix}_{grade}"] = round(counts.get(grade, 0) / total_count, 4)

        rows.append(row)

    return pd.DataFrame(rows)


def run_analysis(
    input_file: str = "results/fact_testing.csv",
    output_dir: str = "results/analysis",
) -> list[Path]:
    df = pd.read_csv(input_file)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    generated_files: list[Path] = []
    for attribute in GROUP_ATTRIBUTES:
        ratio_df = calculate_error_ratios(df.groupby(attribute), ERROR_LEVEL_COLUMNS)
        target = output_path / f"error_ratios_by_{attribute}.csv"
        ratio_df.to_csv(target, index=False)
        generated_files.append(target)
        print(f"Saved analysis for {attribute} to {target}")

    return generated_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate qualitative search error ratios.")
    parser.add_argument("--input-file", default="results/fact_testing.csv", help="Input CSV to summarize.")
    parser.add_argument(
        "--output-dir",
        default="results/analysis",
        help="Directory for grouped ratio CSVs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_analysis(input_file=args.input_file, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
