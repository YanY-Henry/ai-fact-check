# AI Fact Check

Lightweight evaluation code for grounded numeric fact retrieval in LLM systems.

This repository began as a research prototype for comparing three access modes on public numeric facts:
- `no-web`: the model answers from parametric knowledge only
- `web-search`: the model uses built-in search or browsing support
- `agentic`: a lightweight search pipeline rewrites queries, retrieves evidence, and validates answers

The benchmark focuses on 20 socioeconomic and health indicators across 15 countries. Outputs are scored against reference values using relative error and qualitative error levels (`A-F`).

## Repository layout

- `grounded_numbers/`
  Shared benchmark definitions, parsing helpers, scoring logic, runtime config, and model adapters.
- `no_web_test.py`
  Runs the no-search benchmark for GPT, Qwen, or Gemini.
- `prompt_gen.py`
  Generates reusable prompt files for the benchmark.
- `analysis.py`
  Aggregates grouped error-level ratios from `results/fact_testing.csv`.
- `batch_analysis.py`
  Summarizes per-round accuracy for the search-agent batch runner.
- `search_agent/`
  Agentic search prototype with query rewriting, retrieval-backed validation, and batch execution.
- `claude_test/`
  Claude-specific benchmark runners kept as optional provider experiments.

## Quick start

Set the API keys you need:

```bash
export OPENAI_API_KEY=...
export GEMINI_API_KEY=...
export DASHSCOPE_API_KEY=...
export ANTHROPIC_API_KEY=...
```

Generate prompt files:

```bash
python prompt_gen.py
```

Run the no-web benchmark:

```bash
python no_web_test.py --model gemini
```

Summarize grouped error ratios:

```bash
python analysis.py
```

## Notes

- Scripts now use shared helpers in `grounded_numbers/` and avoid executing experiments on import.
- API keys are read from environment variables only.
- Existing CSVs in `results/` are preserved as historical pilot artifacts.
