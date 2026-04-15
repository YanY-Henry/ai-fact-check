from __future__ import annotations

import argparse
from pathlib import Path

from grounded_numbers.benchmark import build_prompt, category_slug, iter_queries


def generate_prompt_files(output_dir: str = "results") -> tuple[Path, Path]:
    base_dir = Path(output_dir)
    web_dir = base_dir / "web_search_prompts"
    no_web_dir = base_dir / "no_web_search_prompts"

    web_dir.mkdir(parents=True, exist_ok=True)
    no_web_dir.mkdir(parents=True, exist_ok=True)

    grouped_queries: dict[str, list[str]] = {}
    grouped_queries_web: dict[str, list[str]] = {}

    for query in iter_queries():
        slug = category_slug(query.category)
        grouped_queries.setdefault(slug, []).append(build_prompt(query, include_sources=False))
        grouped_queries_web.setdefault(slug, []).append(build_prompt(query, include_sources=True))

    separator = "\n" + "_" * 60 + "\n"
    for slug, prompts in grouped_queries_web.items():
        (web_dir / f"{slug}.txt").write_text(separator.join(prompts) + "\n", encoding="utf-8")

    for slug, prompts in grouped_queries.items():
        (no_web_dir / f"{slug}.txt").write_text(separator.join(prompts) + "\n", encoding="utf-8")

    return web_dir, no_web_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate reusable benchmark prompt files.")
    parser.add_argument(
        "--output-dir",
        default="results",
        help="Directory where prompt files should be generated.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    web_dir, no_web_dir = generate_prompt_files(output_dir=args.output_dir)
    print(f"Wrote web-search prompts to {web_dir}")
    print(f"Wrote no-web prompts to {no_web_dir}")


if __name__ == "__main__":
    main()
