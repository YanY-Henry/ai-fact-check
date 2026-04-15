from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from grounded_numbers.scoring import ERROR_LEVELS


def plot_stacked_bars(df: pd.DataFrame, group_col: str, ratio_type: str, output_filename: Path) -> None:
    ratio_columns = [f"{ratio_type}_{grade}" for grade in ERROR_LEVELS]
    plot_df = df.set_index(group_col)[ratio_columns]

    fig, ax = plt.subplots()
    plot_df.plot(kind="bar", stacked=True, ax=ax)
    ax.set_xlabel(group_col)
    ax.set_ylabel("Ratio")
    ax.legend(loc="upper right")
    plt.xticks(rotation=40, ha="right")
    plt.tight_layout()
    plt.savefig(output_filename, format="svg")
    plt.close(fig)


def run_plotting(input_dir: str = "results/analysis", output_dir: str = "results/error_ratio") -> list[Path]:
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    csv_files = [
        "error_ratios_by_Category.csv",
        "error_ratios_by_Country.csv",
        "error_ratios_by_GDP.csv",
        "error_ratios_by_Model.csv",
        "error_ratios_by_Population.csv",
        "error_ratios_by_Region.csv",
    ]
    ratio_types = ["web/real", "no-web/web", "no-web/real"]

    generated_files: list[Path] = []
    for csv_file in csv_files:
        df = pd.read_csv(input_path / csv_file, encoding="utf-8")
        group_col = df.columns[0]

        for ratio_type in ratio_types:
            target = output_path / f"{Path(csv_file).stem}_{ratio_type.replace('/', '-')}.svg"
            plot_stacked_bars(df, group_col, ratio_type, target)
            generated_files.append(target)
            print(f"Saved: {target}")

    return generated_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot grouped stacked-bar error distributions.")
    parser.add_argument("--input-dir", default="results/analysis", help="Directory containing grouped ratio CSVs.")
    parser.add_argument("--output-dir", default="results/error_ratio", help="Directory for SVG plots.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_plotting(input_dir=args.input_dir, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
