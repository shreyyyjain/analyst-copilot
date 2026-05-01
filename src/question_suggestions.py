from __future__ import annotations

from .loader import DatasetProfile


def _pretty(column_name: str) -> str:
    return column_name.replace("_", " ")


def generate_suggested_questions(profile: DatasetProfile) -> list[str]:
    suggestions: list[str] = []

    if profile.numeric_columns and profile.categorical_columns:
        metric = profile.numeric_columns[0]
        dimension = profile.categorical_columns[0]
        suggestions.append(f"Compare {_pretty(metric)} by {_pretty(dimension)}")
        suggestions.append(f"Show average {_pretty(metric)} by {_pretty(dimension)}")

    if len(profile.numeric_columns) >= 2:
        first_metric = profile.numeric_columns[0]
        second_metric = profile.numeric_columns[1]
        suggestions.append(f"What is the relationship between {_pretty(first_metric)} and {_pretty(second_metric)}?")

    if profile.numeric_columns and profile.datetime_columns:
        metric = profile.numeric_columns[0]
        suggestions.append(f"What is the monthly {_pretty(metric)} trend?")

    if profile.categorical_columns:
        dimension = profile.categorical_columns[0]
        suggestions.append(f"Count records by {_pretty(dimension)}")

    if len(profile.numeric_columns) >= 2:
        metric = profile.numeric_columns[0]
        dimension = profile.numeric_columns[1]
        suggestions.append(f"Summarize {_pretty(metric)} by {_pretty(dimension)}")

    deduped: list[str] = []
    seen: set[str] = set()
    for suggestion in suggestions:
        normalized = suggestion.strip().lower()
        if normalized not in seen:
            deduped.append(suggestion)
            seen.add(normalized)

    return deduped[:6]
