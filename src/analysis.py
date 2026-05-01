from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any

import numpy as np
import pandas as pd

from .question_parser import FilterClause, ParsedQuestion
from .utils import format_currency, format_number, format_percent


@dataclass
class SummaryMetric:
    label: str
    value: str
    detail: str | None = None


@dataclass
class AnalysisResult:
    question: str
    intent: str
    supported: bool
    direct_answer: str
    explanation: str
    logic_used: str
    summary_metrics: list[SummaryMetric] = field(default_factory=list)
    chart_type: str | None = None
    chart_title: str = ""
    chart_data: pd.DataFrame = field(default_factory=pd.DataFrame)
    table_data: pd.DataFrame = field(default_factory=pd.DataFrame)
    filters_applied: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    result_summary: dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["chart_data"] = self.chart_data.to_dict(orient="records")
        payload["table_data"] = self.table_data.to_dict(orient="records")
        return payload


def _apply_filters(df: pd.DataFrame, filters: list[FilterClause]) -> tuple[pd.DataFrame, list[str]]:
    working_df = df.copy()
    applied: list[str] = []
    for filter_clause in filters:
        if filter_clause.column not in working_df.columns:
            continue
        series = working_df[filter_clause.column]
        if filter_clause.operator == "==":
            working_df = working_df[series.astype(str) == str(filter_clause.value)]
            applied.append(f"{filter_clause.column} = {filter_clause.value}")
        elif filter_clause.operator == ">":
            working_df = working_df[pd.to_numeric(series, errors="coerce") > float(filter_clause.value)]
            applied.append(f"{filter_clause.column} > {filter_clause.value}")
        elif filter_clause.operator == "<":
            working_df = working_df[pd.to_numeric(series, errors="coerce") < float(filter_clause.value)]
            applied.append(f"{filter_clause.column} < {filter_clause.value}")
        elif filter_clause.operator == "between":
            low, high = filter_clause.value
            numeric_series = pd.to_numeric(series, errors="coerce")
            working_df = working_df[(numeric_series >= float(low)) & (numeric_series <= float(high))]
            applied.append(f"{filter_clause.column} between {low} and {high}")
    return working_df, applied


def _select_numeric_columns(df: pd.DataFrame) -> list[str]:
    return [column for column in df.columns if pd.api.types.is_numeric_dtype(df[column])]


def _select_categorical_columns(df: pd.DataFrame) -> list[str]:
    return [
        column
        for column in df.columns
        if not pd.api.types.is_numeric_dtype(df[column]) and not pd.api.types.is_datetime64_any_dtype(df[column])
    ]


def _format_metric_value(column: str | None, value: Any) -> str:
    if column is None:
        return format_number(value)
    lowered = column.lower()
    if any(keyword in lowered for keyword in ["revenue", "profit", "spend", "cost", "sales", "income"]):
        return format_currency(value)
    if any(keyword in lowered for keyword in ["rate", "score", "conversion", "satisfaction"]):
        return format_percent(value)
    return format_number(value)


def _build_summary_metrics_from_grouped(grouped: pd.DataFrame, metric_column: str | None, dimension_column: str | None) -> list[SummaryMetric]:
    metrics: list[SummaryMetric] = []
    if grouped.empty:
        return metrics
    if metric_column and metric_column in grouped.columns:
        top_row = grouped.iloc[0]
        metrics.append(
            SummaryMetric(
                label="Top segment",
                value=str(top_row[dimension_column]) if dimension_column else "n/a",
                detail=_format_metric_value(metric_column, top_row[metric_column]),
            )
        )
        if len(grouped) > 1:
            metrics.append(
                SummaryMetric(
                    label="Runner-up",
                    value=str(grouped.iloc[1][dimension_column]) if dimension_column else "n/a",
                    detail=_format_metric_value(metric_column, grouped.iloc[1][metric_column]),
                )
            )
        metrics.append(
            SummaryMetric(
                label="Segments",
                value=format_number(len(grouped)),
                detail="groups analyzed",
            )
        )
    return metrics


def _should_bucket_numeric_dimension(series: pd.Series) -> bool:
    values = pd.to_numeric(series.dropna(), errors="coerce")
    if values.empty:
        return False
    unique_count = values.nunique(dropna=True)
    non_integer_ratio = (values % 1 != 0).mean()
    return unique_count > 10 and non_integer_ratio >= 0.1


def _bucket_numeric_dimension(series: pd.Series, bins: int = 6) -> pd.Series:
    numeric_values = pd.to_numeric(series, errors="coerce")
    try:
        bucketed = pd.cut(numeric_values, bins=bins, include_lowest=True)
    except ValueError:
        bucketed = pd.cut(numeric_values, bins=max(3, bins // 2), include_lowest=True)
    return bucketed.astype(str).fillna("Unknown")


def compute_data_health(df: pd.DataFrame) -> dict[str, Any]:
    total_cells = int(df.shape[0] * df.shape[1])
    missing_cells = int(df.isna().sum().sum())
    missing_pct = (missing_cells / total_cells * 100) if total_cells else 0.0
    duplicate_rows = int(df.duplicated().sum())
    numeric_columns = _select_numeric_columns(df)
    outlier_rows = 0
    if numeric_columns:
        numeric_df = df[numeric_columns].dropna()
        if not numeric_df.empty:
            q1 = numeric_df.quantile(0.25)
            q3 = numeric_df.quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            outlier_mask = (numeric_df < lower) | (numeric_df > upper)
            outlier_rows = int(outlier_mask.any(axis=1).sum())
    return {
        "missing_cells": missing_cells,
        "missing_pct": missing_pct,
        "duplicate_rows": duplicate_rows,
        "outlier_rows": outlier_rows,
    }


def analyze_question(df: pd.DataFrame, parsed: ParsedQuestion) -> AnalysisResult:
    working_df, applied_filters = _apply_filters(df, parsed.filters)
    if working_df.empty:
        return AnalysisResult(
            question=parsed.original_question,
            intent=parsed.intent,
            supported=False,
            direct_answer="No rows matched the selected filters.",
            explanation="Try a broader filter or a different category value.",
            logic_used="Applied filters returned zero rows.",
            chart_title="",
            chart_data=pd.DataFrame(),
            table_data=pd.DataFrame(),
            filters_applied=applied_filters,
            notes=parsed.notes + ["No rows matched."],
        )

    if parsed.intent == "unsupported":
        return _unsupported_result(parsed, applied_filters, "I could not map that question to a supported analysis pattern.")

    metric_column = parsed.metric_column or next((col for col in _select_numeric_columns(working_df) if col not in applied_filters), None)
    dimension_column = parsed.grouping_dimension_column or parsed.dimension_column or next(iter(_select_categorical_columns(working_df)), None)
    time_column = parsed.time_column
    numeric_columns = _select_numeric_columns(working_df)

    if parsed.intent == "trend":
        if not metric_column or not time_column:
            return _unsupported_result(parsed, applied_filters, "I need both a date-like column and a numeric metric to show a trend.")
        trend_df = working_df[[time_column, metric_column]].dropna().sort_values(time_column).copy()
        if trend_df.empty:
            return _unsupported_result(parsed, applied_filters, "The selected trend columns do not contain enough non-null data.")
        trend_df[time_column] = pd.to_datetime(trend_df[time_column], errors="coerce")
        trend_df = trend_df.dropna(subset=[time_column])
        if trend_df.empty:
            return _unsupported_result(parsed, applied_filters, "I could not parse the date column for a time trend.")
        grouped = (
            trend_df.groupby(pd.Grouper(key=time_column, freq="MS"))[metric_column]
            .agg(parsed.aggregation)
            .reset_index()
            .dropna()
        )
        if grouped.empty:
            return _unsupported_result(parsed, applied_filters, "I could not build a time series from the selected data.")
        first_value = grouped.iloc[0][metric_column]
        last_value = grouped.iloc[-1][metric_column]
        change_value = last_value - first_value
        change_pct = ((change_value / first_value) * 100) if first_value not in (0, None) else np.nan
        direction = "increased" if change_value >= 0 else "decreased"
        direct_answer = (
            f"{metric_column.replace('_', ' ').title()} {direction} from {_format_metric_value(metric_column, first_value)} "
            f"to {_format_metric_value(metric_column, last_value)} over the selected period."
        )
        explanation = (
            f"This trend is based on monthly aggregation of {metric_column.replace('_', ' ')}. "
            f"The series moved {direction} overall, with a {format_percent(change_pct, 1) if pd.notna(change_pct) else 'n/a'} change."
        )
        logic = f"Equivalent pandas logic: df.groupby(pd.Grouper(key='{time_column}', freq='MS'))['{metric_column}'].{parsed.aggregation}()"
        metrics = [
            SummaryMetric("First period", _format_metric_value(metric_column, first_value)),
            SummaryMetric("Latest period", _format_metric_value(metric_column, last_value)),
            SummaryMetric("Change", f"{_format_metric_value(metric_column, change_value)} ({format_percent(change_pct, 1) if pd.notna(change_pct) else 'n/a'})"),
        ]
        return AnalysisResult(
            question=parsed.original_question,
            intent=parsed.intent,
            supported=True,
            direct_answer=direct_answer,
            explanation=explanation,
            logic_used=logic,
            summary_metrics=metrics,
            chart_type="line",
            chart_title=f"{metric_column.replace('_', ' ').title()} over time",
            chart_data=grouped,
            table_data=grouped,
            filters_applied=applied_filters,
            notes=parsed.notes,
            result_summary={"rows_analyzed": len(trend_df), "grouped_periods": len(grouped)},
        )

    if parsed.intent in {"comparison", "grouping", "ranking"}:
        if not metric_column and not dimension_column:
            return _unsupported_result(parsed, applied_filters, "I need at least one category and one numeric metric to compare results.")
        if not dimension_column:
            dimension_column = next(iter(working_df.columns), None)
        if parsed.aggregation == "count":
            metric_column = None
        if not metric_column:
            if parsed.aggregation == "count":
                metric_column = None
            else:
                metric_column = next(iter(numeric_columns), None)
        if not dimension_column:
            return _unsupported_result(parsed, applied_filters, "I could not find a suitable category column for comparison.")
        if metric_column:
            grouping_column = dimension_column
            bucketed = False
            if dimension_column in numeric_columns and _should_bucket_numeric_dimension(working_df[dimension_column]):
                bucketed = True
                bucket_column = f"{dimension_column}_bucket"
                working_df = working_df.copy()
                working_df[bucket_column] = _bucket_numeric_dimension(working_df[dimension_column])
                grouping_column = bucket_column
            if parsed.aggregation == "sum" and dimension_column in numeric_columns and metric_column != dimension_column:
                aggregation = "mean"
            else:
                aggregation = parsed.aggregation
            grouped = (
                working_df.groupby(grouping_column, dropna=False)[metric_column]
                .agg(aggregation)
                .sort_values(ascending=not parsed.sort_desc)
                .reset_index()
            )
            chart_type = "bar"
            chart_data = grouped.head(parsed.limit)
            top_row = chart_data.iloc[0]
            direction_word = "highest" if parsed.sort_desc else "lowest"
            if parsed.intent == "grouping":
                grouped_preview = ", ".join(
                    f"{row[grouping_column]} ({_format_metric_value(metric_column, row[metric_column])})"
                    for _, row in chart_data.iterrows()
                )
                direct_answer = f"{metric_column.replace('_', ' ').title()} by {dimension_column.replace('_', ' ')}: {grouped_preview}."
            else:
                direct_answer = (
                    f"{top_row[grouping_column]} has the {direction_word} {metric_column.replace('_', ' ')} at "
                    f"{_format_metric_value(metric_column, top_row[metric_column])}."
                )
            if bucketed:
                explanation = (
                    f"I grouped the data by {dimension_column.replace('_', ' ')} ranges and aggregated {metric_column.replace('_', ' ')} using {aggregation}. "
                    f"This keeps numeric groupings readable while preserving the overall pattern."
                )
                logic = (
                    f"Equivalent pandas logic: df['{dimension_column}']=pd.cut(df['{dimension_column}'], bins=6); "
                    f"df.groupby('{grouping_column}')['{metric_column}'].{aggregation}()"
                )
            else:
                explanation = (
                    f"I grouped the data by {dimension_column.replace('_', ' ')} and aggregated {metric_column.replace('_', ' ')} using {aggregation}. "
                    f"This reflects the requested summary across the available groups."
                )
                logic = f"Equivalent pandas logic: df.groupby('{dimension_column}')['{metric_column}'].{aggregation}().sort_values(ascending={str(not parsed.sort_desc)})"
            metrics = _build_summary_metrics_from_grouped(chart_data, metric_column, grouping_column)
            return AnalysisResult(
                question=parsed.original_question,
                intent=parsed.intent,
                supported=True,
                direct_answer=direct_answer,
                explanation=explanation,
                logic_used=logic,
                summary_metrics=metrics,
                chart_type=chart_type,
                chart_title=f"{metric_column.replace('_', ' ').title()} by {dimension_column.replace('_', ' ').title()}",
                chart_data=chart_data,
                table_data=grouped,
                filters_applied=applied_filters,
                notes=parsed.notes,
                result_summary={"groups": len(grouped), "bucketed": bucketed},
            )

        grouping_column = dimension_column
        bucketed = False
        if dimension_column in numeric_columns and _should_bucket_numeric_dimension(working_df[dimension_column]):
            bucketed = True
            bucket_column = f"{dimension_column}_bucket"
            working_df = working_df.copy()
            working_df[bucket_column] = _bucket_numeric_dimension(working_df[dimension_column])
            grouping_column = bucket_column

        counts = working_df.groupby(grouping_column, dropna=False).size().reset_index(name="count")
        if pd.api.types.is_numeric_dtype(working_df[dimension_column]) and not bucketed and not parsed.explicit_limit:
            counts = counts.sort_values(by=dimension_column, ascending=True)
        else:
            counts = counts.sort_values(by="count", ascending=not parsed.sort_desc)

        if parsed.explicit_limit:
            chart_data = counts.head(parsed.limit)
        else:
            chart_data = counts if len(counts) <= 50 else counts.head(50)
        grouped_preview = ", ".join(
            f"{row[grouping_column]} ({format_number(row['count'])})"
            for _, row in chart_data.iterrows()
        )
        direct_answer = f"Record count by {dimension_column.replace('_', ' ')}: {grouped_preview}."
        if bucketed:
            explanation = f"I grouped the records by {dimension_column.replace('_', ' ')} ranges and counted rows to keep numeric groupings readable."
            logic = f"Equivalent pandas logic: df['{dimension_column}']=pd.cut(df['{dimension_column}'], bins=6); df.groupby('{grouping_column}').size()"
        else:
            explanation = f"I grouped the records by {dimension_column.replace('_', ' ')} and counted rows because no separate numeric metric was requested."
            logic = f"Equivalent pandas logic: df.groupby('{dimension_column}').size().sort_values(ascending={str(not parsed.sort_desc)})"
        metrics = [SummaryMetric("Groups", format_number(len(counts))), SummaryMetric("Top group", str(chart_data.iloc[0][grouping_column]), format_number(chart_data.iloc[0]['count']))]
        return AnalysisResult(
            question=parsed.original_question,
            intent=parsed.intent,
            supported=True,
            direct_answer=direct_answer,
            explanation=explanation,
            logic_used=logic,
            summary_metrics=metrics,
            chart_type="bar",
            chart_title=f"Record count by {dimension_column.replace('_', ' ').title()}",
            chart_data=chart_data,
            table_data=counts,
            filters_applied=applied_filters,
            notes=parsed.notes,
            result_summary={"groups": len(counts), "bucketed": bucketed},
        )

    if parsed.intent == "correlation":
        numeric_columns = _select_numeric_columns(working_df)
        if len(numeric_columns) < 2:
            return _unsupported_result(parsed, applied_filters, "I need at least two numeric columns to evaluate correlation.")
        first_column = parsed.metric_column if parsed.metric_column in numeric_columns else numeric_columns[0]
        second_column = parsed.secondary_metric_column if parsed.secondary_metric_column in numeric_columns else next(
            column for column in numeric_columns if column != first_column
        )
        pair_df = working_df[[first_column, second_column]].dropna()
        if pair_df.empty:
            return _unsupported_result(parsed, applied_filters, "There was not enough numeric data to calculate a correlation.")
        corr_value = pair_df[first_column].corr(pair_df[second_column])
        if pd.isna(corr_value):
            return _unsupported_result(parsed, applied_filters, "I could not calculate a stable correlation for these columns.")
        strength = "strong" if abs(corr_value) >= 0.7 else "moderate" if abs(corr_value) >= 0.4 else "weak"
        direction = "positive" if corr_value >= 0 else "negative"
        direct_answer = (
            f"{first_column.replace('_', ' ').title()} and {second_column.replace('_', ' ').title()} have a {strength} {direction} correlation of {corr_value:.2f}."
        )
        explanation = (
            f"The correlation uses a simple Pearson calculation across the two numeric columns. "
            f"A value near 1 or -1 means the variables move together more consistently."
        )
        logic = f"Equivalent pandas logic: df[['{first_column}', '{second_column}']].corr().iloc[0, 1]"
        metrics = [
            SummaryMetric("Correlation", f"{corr_value:.2f}"),
            SummaryMetric("Relationship", f"{strength} {direction}"),
            SummaryMetric("Rows used", format_number(len(pair_df))),
        ]
        chart_data = pair_df.rename(columns={first_column: first_column.replace('_', ' ').title(), second_column: second_column.replace('_', ' ').title()})
        return AnalysisResult(
            question=parsed.original_question,
            intent=parsed.intent,
            supported=True,
            direct_answer=direct_answer,
            explanation=explanation,
            logic_used=logic,
            summary_metrics=metrics,
            chart_type="scatter",
            chart_title=f"{first_column.replace('_', ' ').title()} vs {second_column.replace('_', ' ').title()}",
            chart_data=chart_data,
            table_data=pair_df,
            filters_applied=applied_filters,
            notes=parsed.notes,
            result_summary={"correlation": float(corr_value)},
        )

    if parsed.intent == "filter":
        if not applied_filters:
            return _unsupported_result(parsed, applied_filters, "I could not identify a clear filter condition in the question.")
        grouped_dimension = parsed.grouping_dimension_column or dimension_column
        if metric_column and grouped_dimension:
            grouped = (
                working_df.groupby(grouped_dimension, dropna=False)[metric_column]
                .agg(parsed.aggregation)
                .sort_values(ascending=not parsed.sort_desc)
                .reset_index()
            )
            chart_data = grouped.head(parsed.limit)
            grouped_segments = ", ".join(
                f"{row[grouped_dimension]} ({_format_metric_value(metric_column, row[metric_column])})"
                for _, row in chart_data.iterrows()
            )
            return AnalysisResult(
                question=parsed.original_question,
                intent=parsed.intent,
                supported=True,
                direct_answer=f"After filtering, {metric_column.replace('_', ' ')} by {grouped_dimension.replace('_', ' ')} is {grouped_segments}.",
                explanation=f"I first applied the requested filters, then summarized {metric_column.replace('_', ' ')} by {grouped_dimension.replace('_', ' ')}.",
                logic_used=f"Filter clauses: {applied_filters}; then group by '{grouped_dimension}' and aggregate '{metric_column}'.",
                summary_metrics=[
                    SummaryMetric("Filtered rows", format_number(len(working_df))),
                    SummaryMetric("Groups", format_number(len(grouped))),
                ],
                chart_type="bar",
                chart_title=f"{metric_column.replace('_', ' ').title()} after filtering",
                chart_data=chart_data,
                table_data=grouped,
                filters_applied=applied_filters,
                notes=parsed.notes,
                result_summary={"rows_after_filter": len(working_df)},
            )
        return AnalysisResult(
            question=parsed.original_question,
            intent=parsed.intent,
            supported=True,
            direct_answer=f"The filters reduced the dataset to {format_number(len(working_df))} rows.",
            explanation="The question was interpreted as a filter-only request, so I summarized the number of matching rows.",
            logic_used=f"Applied filters: {applied_filters}",
            summary_metrics=[SummaryMetric("Filtered rows", format_number(len(working_df)))],
            chart_type=None,
            chart_title="",
            chart_data=pd.DataFrame(),
            table_data=working_df.head(10),
            filters_applied=applied_filters,
            notes=parsed.notes,
            result_summary={"rows_after_filter": len(working_df)},
        )

    return _unsupported_result(parsed, applied_filters, "I could not map that question to a supported analysis pattern.")


def _unsupported_result(parsed: ParsedQuestion, applied_filters: list[str], message: str) -> AnalysisResult:
    return AnalysisResult(
        question=parsed.original_question,
        intent=parsed.intent,
        supported=False,
        direct_answer=message,
        explanation="Try asking about trends, comparisons, rankings, correlations, or filters.",
        logic_used="No supported analysis path was selected.",
        summary_metrics=[],
        chart_type=None,
        chart_title="",
        chart_data=pd.DataFrame(),
        table_data=pd.DataFrame(),
        filters_applied=applied_filters,
        notes=parsed.notes + ["Unsupported question."],
        result_summary={},
    )
