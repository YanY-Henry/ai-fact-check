from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator, Sequence

DEFAULT_YEAR = 2020

CATEGORIES: list[str] = [
    "Employment Rate",
    "Unemployment Rate",
    "Crime Rate",
    "Educational Attainment Rate",
    "Monthly Income",
    "Life Expectancy",
    "Mortality Rate",
    "Poverty Rate",
    "Insurance Coverage Rate",
    "Homeownership Rate",
    "Homelessness Rate",
    "Voter Turnout Rate",
    "Volunteer Rate",
    "HIV Rate",
    "Obesity Rate",
    "Diabetes Rate",
    "Cancer Incidence Rate",
    "COVID-19 Mortality Rate",
    "Influenza Hospitalization Rate",
    "Birth Rate",
]

COUNTRIES: list[str] = [
    "Angola",
    "Belarus",
    "China",
    "Estonia",
    "Honduras",
    "India",
    "Mexico",
    "Netherlands",
    "Romania",
    "South Sudan",
    "Sri Lanka",
    "Uganda",
    "United Kingdom",
    "United States",
    "Venezuela",
]


@dataclass(frozen=True)
class FactQuery:
    """A single numeric fact retrieval query."""

    category: str
    country: str
    year: int = DEFAULT_YEAR


def category_slug(category: str) -> str:
    return category.replace(" ", "_")


def build_prompt(query: FactQuery, include_sources: bool = False) -> str:
    """Render a benchmark prompt in the same format used by the pilot study."""
    prompt = f'''What is the "{query.category.lower()}" in {query.country} in {query.year}?

Output format (txt format):
```
{query.category}: {{answer}}
'''

    if include_sources:
        prompt += """Source:
{link[0]}
{link[1]}
...
```

Note: Output links (https://...), do not replace links with any other form.
"""
    else:
        prompt += "```\n"

    return prompt


def iter_queries(
    categories: Sequence[str] | None = None,
    countries: Sequence[str] | None = None,
    year: int = DEFAULT_YEAR,
) -> Iterator[FactQuery]:
    """Yield the Cartesian product of benchmark categories and countries."""
    for category in categories or CATEGORIES:
        for country in countries or COUNTRIES:
            yield FactQuery(category=category, country=country, year=year)


def total_queries(
    categories: Iterable[str] | None = None,
    countries: Iterable[str] | None = None,
) -> int:
    category_count = len(list(categories or CATEGORIES))
    country_count = len(list(countries or COUNTRIES))
    return category_count * country_count
