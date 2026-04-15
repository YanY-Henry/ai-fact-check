from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.transforms as transforms
import pandas as pd
from matplotlib.patches import Rectangle


def import_venn2():
    try:
        from matplotlib_venn import venn2
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("matplotlib-venn is not installed.") from exc
    return venn2


def compute_venn_counts(subset_df: pd.DataFrame) -> tuple[int, int, int, int, int]:
    total = len(subset_df)
    count_no_web = subset_df["Error Level (no-web vs real)"].eq("A").sum()
    count_web = subset_df["Error Level (web vs real)"].eq("A").sum()
    count_both = subset_df[
        (subset_df["Error Level (no-web vs real)"] == "A")
        & (subset_df["Error Level (web vs real)"] == "A")
    ].shape[0]
    only_no_web = count_no_web - count_both
    only_web = count_web - count_both
    neither_count = total - (only_no_web + only_web + count_both)
    return total, count_no_web, count_web, count_both, neither_count


def draw_venn_panel(ax: plt.Axes, subset_df: pd.DataFrame, title: str, scale_factor: float = 2.0) -> None:
    total, count_no_web, count_web, count_both, neither_count = compute_venn_counts(subset_df)
    only_no_web = count_no_web - count_both
    only_web = count_web - count_both

    rect = Rectangle(
        (-1.5, -1.5),
        3.0,
        3.0,
        linewidth=2,
        edgecolor="black",
        facecolor="whitesmoke",
    )
    ax.add_patch(rect)
    ax.text(0, 1.3, f"neither = {neither_count}", ha="center", va="bottom", fontsize=18)

    venn = import_venn2()(
        subsets=(only_no_web, only_web, count_both),
        set_labels=("no-web≈real", "web≈real"),
        ax=ax,
    )

    transform = transforms.Affine2D().scale(scale_factor, scale_factor) + ax.transData
    for patch_id in ["10", "01", "11"]:
        patch = venn.get_patch_by_id(patch_id)
        if patch:
            patch.set_transform(transform)
    for label_id in ["10", "01", "11"]:
        label = venn.get_label_by_id(label_id)
        if label:
            label.set_transform(transform)
    for label in venn.set_labels:
        if label:
            label.set_transform(transform)

    ax.set_title(
        f"{title}\ntotal={total}\nno-web≈real: {count_no_web}, web≈real: {count_web}\nboth={count_both}, neither={neither_count}",
        fontsize=18,
    )
    ax.set_xlim(-2, 2)
    ax.set_ylim(-2, 2)
    ax.axis("off")


def make_grid(num_items: int) -> tuple[int, int]:
    cols = math.ceil(math.sqrt(num_items))
    rows = math.ceil(num_items / cols)
    return rows, cols


def render_model_overview(df: pd.DataFrame, output_dir: Path) -> Path:
    unique_models = df["Model"].dropna().unique()
    rows, cols = make_grid(len(unique_models))

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 7, rows * 7), constrained_layout=True)
    axes_list = [axes] if len(unique_models) == 1 else axes.flatten()

    for index, model in enumerate(unique_models):
        subset_df = df[df["Model"] == model]
        draw_venn_panel(axes_list[index], subset_df, title=f"Model: {model}")

    for index in range(len(unique_models), len(axes_list)):
        axes_list[index].axis("off")

    target = output_dir / "venn_model.svg"
    plt.savefig(target, format="svg")
    plt.close(fig)
    return target


def render_attribute_breakdowns(df: pd.DataFrame, output_dir: Path) -> list[Path]:
    generated_files: list[Path] = []
    other_attributes = ["Country", "Category", "Population", "GDP", "Region"]

    for model in df["Model"].dropna().unique():
        model_dir = output_dir / str(model)
        model_dir.mkdir(parents=True, exist_ok=True)
        subset_model_df = df[df["Model"] == model]

        for attribute in other_attributes:
            unique_values = subset_model_df[attribute].dropna().unique()
            rows, cols = make_grid(len(unique_values))

            fig, axes = plt.subplots(rows, cols, figsize=(cols * 7, rows * 7), constrained_layout=True)
            axes_list = [axes] if len(unique_values) == 1 else axes.flatten()

            for index, value in enumerate(unique_values):
                subset_df = subset_model_df[subset_model_df[attribute] == value]
                count_both = (
                    (subset_df["Error Level (no-web vs real)"] == "A")
                    & (subset_df["Error Level (web vs real)"] == "A")
                ).sum()
                scale_factor = 2.0 if count_both else 1.0
                draw_venn_panel(
                    axes_list[index],
                    subset_df,
                    title=f"{attribute}: {value}",
                    scale_factor=scale_factor,
                )

            for index in range(len(unique_values), len(axes_list)):
                axes_list[index].axis("off")

            target = model_dir / f"venn_{model}_{attribute}.svg"
            plt.savefig(target, format="svg")
            plt.close(fig)
            generated_files.append(target)

    return generated_files


def run_venn_plots(input_file: str = "results/fact_testing.csv", output_dir: str = "results/venn") -> list[Path]:
    df = pd.read_csv(input_file)
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    generated_files = [render_model_overview(df, target_dir)]
    generated_files.extend(render_attribute_breakdowns(df, target_dir))
    return generated_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render Venn diagrams for search accuracy comparisons.")
    parser.add_argument("--input-file", default="results/fact_testing.csv", help="CSV file with merged evaluation data.")
    parser.add_argument("--output-dir", default="results/venn", help="Directory for SVG outputs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for target in run_venn_plots(input_file=args.input_file, output_dir=args.output_dir):
        print(f"Saved: {target}")


if __name__ == "__main__":
    main()
