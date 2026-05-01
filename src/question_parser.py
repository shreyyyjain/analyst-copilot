from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

import pandas as pd

from .loader import build_column_lookup_from_df, guess_datetime_column
from .utils import normalize_text


METRIC_SYNONYMS = {
    "revenue": ["revenue", "sales", "turnover", "income"],
    "profit": ["profit", "margin", "earnings"],
    "orders": ["orders", "order count", "transactions", "purchases"],
    "customers": ["customers", "users", "active users", "accounts"],
    "conversion_rate": ["conversion", "conversion rate", "conversion rate %", "win rate"],
    "satisfaction_score": ["satisfaction", "nps", "score", "satisfaction score"],
    "support_tickets": ["tickets", "support tickets", "issues", "cases"],
    "marketing_spend": ["spend", "marketing spend", "ad spend", "cost"],
}

DIMENSION_SYNONYMS = {
    "region": ["region", "market", "territory", "area"],
    "product": ["product", "plan", "item", "service"],
    "channel": ["channel", "source", "segment", "platform"],
    "month": ["month", "date", "time", "period", "week", "day"],
}


@dataclass
class FilterClause:
    column: str
    operator: str
    value: Any


@dataclass
class ParsedQuestion:
    original_question: str
    intent: str
    metric_column: str | None = None
    dimension_column: str | None = None
    grouping_dimension_column: str | None = None
    secondary_metric_column: str | None = None
    time_column: str | None = None
    aggregation: str = "sum"
    limit: int = 5
    sort_desc: bool = True
    filters: list[FilterClause] = field(default_factory=list)
    confidence: float = 0.0
    ambiguous_filter_text: bool = False
    explicit_limit: bool = False
    notes: list[str] = field(default_factory=list)


def _question_has_any(question: str, keywords: list[str]) -> bool:
    return any(keyword in question for keyword in keywords)


def _match_column_from_synonyms(question: str, lookup: dict[str, str], synonyms: dict[str, list[str]]) -> str | None:
    for canonical_column, words in synonyms.items():
        for word in words:
            if normalize_text(word) in question:
                canonical_key = normalize_text(canonical_column)
                for candidate_key, candidate_column in lookup.items():
                    if candidate_key == canonical_key:
                        return candidate_column
                    if normalize_text(candidate_column) == canonical_key:
                        return candidate_column
    return None


def _infer_metric_column(question: str, df: pd.DataFrame, lookup: dict[str, str]) -> str | None:
    for column in df.columns:
        normalized = normalize_text(column)
        if normalized and normalized in question and pd.api.types.is_numeric_dtype(df[column]):
            return column

    metric = _match_column_from_synonyms(question, lookup, METRIC_SYNONYMS)
    if metric:
        return metric

    return None


def _infer_dimension_column(question: str, df: pd.DataFrame, lookup: dict[str, str]) -> str | None:
    for column in df.columns:
        normalized = normalize_text(column)
        if normalized and normalized in question and not pd.api.types.is_numeric_dtype(df[column]) and not pd.api.types.is_datetime64_any_dtype(df[column]):
            return column

    dimension = _match_column_from_synonyms(question, lookup, DIMENSION_SYNONYMS)
    if dimension:
        return dimension

    return None


def _extract_grouping_dimension(question: str, df: pd.DataFrame, lookup: dict[str, str]) -> str | None:
    candidate_columns = list(df.columns)
    patterns = [
        r"\bby\s+([a-z0-9_ ]+)",
        r"\bper\s+([a-z0-9_ ]+)",
        r"\bsplit by\s+([a-z0-9_ ]+)",
        r"\bbreakdown by\s+([a-z0-9_ ]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, question)
        if not match:
            continue
        phrase = normalize_text(match.group(1))
        for column in candidate_columns:
            if normalize_text(column) and normalize_text(column) in phrase:
                return column
        dimension = _match_column_from_synonyms(phrase, lookup, DIMENSION_SYNONYMS)
        if dimension:
            return dimension
    return None


def _infer_time_column(question: str, df: pd.DataFrame) -> str | None:
    if not any(keyword in question for keyword in ["trend", "over time", "monthly", "weekly", "daily", "yearly", "time"]):
        return None

    detected = guess_datetime_column(df)
    if detected:
        return detected

    for column in df.columns:
        if normalize_text(column) in {"date", "month", "time", "week", "day", "timestamp"}:
            return column
    return None


def _extract_numeric_threshold(question: str) -> tuple[str | None, float | None]:
    patterns = [
        (r"(above|greater than|over|more than)\s+(\d+(?:\.\d+)?)", ">"),
        (r"(below|less than|under|fewer than)\s+(\d+(?:\.\d+)?)", "<"),
    ]
    for pattern, operator in patterns:
        match = re.search(pattern, question)
        if match:
            return operator, float(match.group(2))
    between_match = re.search(r"between\s+(\d+(?:\.\d+)?)\s+and\s+(\d+(?:\.\d+)?)", question)
    if between_match:
        return "between", (float(between_match.group(1)), float(between_match.group(2)))
    return None, None


def _extract_filters(question: str, df: pd.DataFrame) -> list[FilterClause]:
    filters: list[FilterClause] = []
    lowered = normalize_text(question)
    categorical_columns = [
        column
        for column in df.columns
        if not pd.api.types.is_numeric_dtype(df[column]) and not pd.api.types.is_datetime64_any_dtype(df[column])
    ]
    for column in categorical_columns:
        series = df[column].dropna().astype(str)
        unique_values = [value for value in series.unique().tolist() if value]
        for value in unique_values:
            normalized_value = normalize_text(value)
            if normalized_value and normalized_value in lowered:
                filters.append(FilterClause(column=column, operator="==", value=value))
                break

    operator, threshold = _extract_numeric_threshold(lowered)
    if operator and threshold is not None:
        numeric_columns = [column for column in df.columns if pd.api.types.is_numeric_dtype(df[column])]
        target_column = None
        for column in numeric_columns:
            if normalize_text(column) in lowered:
                target_column = column
                break
        if target_column is None and numeric_columns:
            target_column = numeric_columns[0]
        if target_column is not None:
            filters.append(FilterClause(column=target_column, operator=operator, value=threshold))

    between_match = re.search(r"between\s+(\d+(?:\.\d+)?)\s+and\s+(\d+(?:\.\d+)?)", lowered)
    if between_match:
        numeric_columns = [column for column in df.columns if pd.api.types.is_numeric_dtype(df[column])]
        target_column = None
        for column in numeric_columns:
            if normalize_text(column) in lowered:
                target_column = column
                break
        if target_column is None and numeric_columns:
            target_column = numeric_columns[0]
        if target_column is not None:
            filters.append(
                FilterClause(
                    column=target_column,
                    operator="between",
                    value=(float(between_match.group(1)), float(between_match.group(2))),
                )
            )

    return filters


def _select_grouping_dimension(
    question: str,
    df: pd.DataFrame,
    lookup: dict[str, str],
    filters: list[FilterClause],
) -> tuple[str | None, str | None]:
    explicit_grouping_dimension = _extract_grouping_dimension(question, df, lookup)
    dimension_column = explicit_grouping_dimension or _infer_dimension_column(question, df, lookup)
    filtered_columns = {filter_clause.column for filter_clause in filters if filter_clause.operator == "=="}

    if explicit_grouping_dimension:
        return explicit_grouping_dimension, explicit_grouping_dimension

    if dimension_column and dimension_column not in filtered_columns:
        return dimension_column, None

    if " by " in f" {question} " or _question_has_any(question, ["group by", "breakdown", "split by", "per "]):
        remaining_columns = [
            column
            for column in df.columns
            if column not in filtered_columns
        ]
        for column in remaining_columns:
            if normalize_text(column) in question:
                return column, None
        if remaining_columns:
            return remaining_columns[0], None

    if dimension_column in filtered_columns:
        return None, None

    return dimension_column, None


def parse_question(question: str, df: pd.DataFrame) -> ParsedQuestion:
    lowered = normalize_text(question)
    lookup = build_column_lookup_from_df(df)

    intent = "unsupported"
    if _question_has_any(lowered, ["correlation", "relationship", "related", "correlate"]):
        intent = "correlation"
    elif _question_has_any(lowered, ["trend", "over time", "monthly", "weekly", "daily", "change over time"]):
        intent = "trend"
    elif _question_has_any(lowered, ["top", "bottom", "highest", "lowest", "rank", "best", "worst"]):
        intent = "ranking"
    elif _question_has_any(lowered, ["compare", "comparison", "versus", "vs", "between"]):
        intent = "comparison"
    elif _question_has_any(lowered, ["filter", "where", "show only", "only", "for ", "with ", "above", "below"]):
        intent = "filter"
    elif " by " in f" {lowered} " or _question_has_any(lowered, ["group by", "breakdown", "split by", "per "]):
        intent = "grouping"

    metric_column = _infer_metric_column(lowered, df, lookup)
    filters = _extract_filters(lowered, df)
    dimension_column, grouping_dimension_column = _select_grouping_dimension(lowered, df, lookup, filters)
    time_column = _infer_time_column(lowered, df)

    aggregation = "mean" if any(keyword in lowered for keyword in ["average", "avg", "mean"]) else "sum"
    if any(keyword in lowered for keyword in ["count", "how many", "number of"]):
        aggregation = "count"

    ambiguous_filter_text = False
    if intent == "filter" and not filters and (grouping_dimension_column or dimension_column):
        intent = "grouping"
        ambiguous_filter_text = True

    if metric_column and dimension_column and metric_column == dimension_column and intent in {"grouping", "filter"}:
        metric_column = None
        aggregation = "count"

    limit_match = re.search(r"top\s+(\d+)", lowered)
    if limit_match:
        limit = max(1, int(limit_match.group(1)))
        sort_desc = True
        explicit_limit = True
    else:
        limit_match = re.search(r"bottom\s+(\d+)", lowered)
        if limit_match:
            limit = max(1, int(limit_match.group(1)))
            sort_desc = False
            explicit_limit = True
        else:
            limit = 5
            sort_desc = True
            explicit_limit = False

    notes: list[str] = []
    if metric_column:
        notes.append(f"Metric detected: {metric_column}")
    if dimension_column:
        notes.append(f"Dimension detected: {dimension_column}")
    if grouping_dimension_column:
        notes.append(f"Grouping dimension detected: {grouping_dimension_column}")
    if time_column:
        notes.append(f"Time column detected: {time_column}")
    if filters:
        notes.append(f"Filters detected: {len(filters)}")
    if ambiguous_filter_text:
        notes.append("Filter-like wording detected without a concrete filter; interpreted as a grouped summary.")

    if intent == "unsupported" and metric_column and dimension_column:
        intent = "grouping"
    if intent == "unsupported" and metric_column and time_column:
        intent = "trend"

    confidence = 0.25
    confidence += 0.2 if metric_column else 0
    confidence += 0.2 if dimension_column else 0
    confidence += 0.2 if time_column else 0
    confidence += 0.15 if intent != "unsupported" else 0
    confidence += 0.1 if filters else 0

    secondary_metric_column = None
    if intent == "correlation":
        numeric_columns = [column for column in df.columns if pd.api.types.is_numeric_dtype(df[column])]
        if len(numeric_columns) >= 2:
            secondary_metric_column = numeric_columns[1] if numeric_columns[0] == metric_column else numeric_columns[0]

    return ParsedQuestion(
        original_question=question,
        intent=intent,
        metric_column=metric_column,
        dimension_column=dimension_column,
        grouping_dimension_column=grouping_dimension_column,
        secondary_metric_column=secondary_metric_column,
        time_column=time_column,
        aggregation=aggregation,
        limit=limit,
        sort_desc=sort_desc,
        filters=filters,
        confidence=min(confidence, 0.99),
        ambiguous_filter_text=ambiguous_filter_text,
        explicit_limit=explicit_limit,
        notes=notes,
    )
