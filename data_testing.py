"""Backwards-compatible benchmark exports for legacy scripts."""

from grounded_numbers.benchmark import CATEGORIES, COUNTRIES

categories = CATEGORIES
countries = COUNTRIES

__all__ = ["categories", "countries"]
