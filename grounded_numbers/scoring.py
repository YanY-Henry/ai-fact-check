from __future__ import annotations

import math

from .parsing import parse_numeric_value

ERROR_LEVELS = ("A", "B", "C", "D", "F")


def compute_relative_error(predicted: object, reference: object) -> float:
    """Compute relative error following the paper's ground-truth denominator."""
    predicted_value = parse_numeric_value(predicted)
    reference_value = parse_numeric_value(reference)

    if predicted_value is None and reference_value is None:
        return 0.0
    if predicted_value is None or reference_value is None:
        return math.inf
    if reference_value == 0:
        return 0.0 if predicted_value == 0 else math.inf

    return abs(predicted_value - reference_value) / abs(reference_value)


def classify_error_level(error: float, has_missing_value: bool = False) -> str:
    if has_missing_value:
        return "F"
    if error < 0.02:
        return "A"
    if error < 0.1:
        return "B"
    if error < 1:
        return "C"
    return "D"


def evaluate_pair(predicted: object, reference: object) -> tuple[float, str]:
    predicted_value = parse_numeric_value(predicted)
    reference_value = parse_numeric_value(reference)

    if predicted_value is None and reference_value is None:
        return 0.0, "A"

    has_missing_value = predicted_value is None or reference_value is None
    error = compute_relative_error(predicted, reference)
    return error, classify_error_level(error, has_missing_value=has_missing_value)
