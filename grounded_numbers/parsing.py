from __future__ import annotations

import math
import re
from typing import Any

CODE_BLOCK_PATTERN = re.compile(r"```(?:[a-zA-Z0-9_-]+)?\s*(.*?)```", re.DOTALL)
NUMBER_PATTERN = re.compile(r"[-+]?\d[\d,]*\.?\d*")


def extract_codeblock_value(llm_output: str) -> str:
    """Extract the value inside a fenced output block when available."""
    match = CODE_BLOCK_PATTERN.search(llm_output)
    if not match:
        return llm_output.strip()

    extracted_text = match.group(1).strip()
    value_match = re.search(r":\s*(.*)", extracted_text)
    return value_match.group(1).strip() if value_match else extracted_text


def parse_numeric_value(value: Any) -> float | None:
    """Best-effort numeric parsing for strings like '42.5%' or '$65.00'."""
    if value is None:
        return None

    if isinstance(value, bool):
        return float(value)

    if isinstance(value, (int, float)):
        try:
            if math.isnan(value):
                return None
        except TypeError:
            pass
        return float(value)

    if not isinstance(value, str):
        return None

    stripped = value.strip()
    if not stripped:
        return None

    lowered = stripped.lower()
    if lowered in {"n/a", "na", "none", "null"}:
        return None

    match = NUMBER_PATTERN.search(stripped.replace(",", ""))
    if not match:
        return None

    try:
        return float(match.group())
    except ValueError:
        return None
