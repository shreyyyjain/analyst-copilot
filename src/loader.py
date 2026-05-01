from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path
from typing import Any

import pandas as pd

from .utils import build_column_lookup, dedupe_columns, normalize_text


@dataclass
class DatasetProfile:
    row_count: int
    column_count: int
    numeric_columns: list[str]
    categorical_columns: list[str]
    datetime_columns: list[str]
    warnings: list[str]


def _read_csv_bytes(raw_bytes: bytes) -> pd.DataFrame:
    attempts = [
        {"sep": ",", "engine": "c"},
        {"sep": None, "engine": "python"},
    ]
    last_error: Exception | None = None
    for options in attempts:
        try:
            return pd.read_csv(io.BytesIO(raw_bytes), **options)
        except Exception as exc:  # pragma: no cover - fallback path
            last_error = exc
    if last_error is not None:
        raise ValueError(f"Could not read CSV file: {last_error}") from last_error
    raise ValueError("Could not read CSV file")


def _coerce_column_types(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    warnings: list[str] = []
    for column in df.columns:
        series = df[column]
        if pd.api.types.is_datetime64_any_dtype(series):
            continue
        if pd.api.types.is_numeric_dtype(series):
            continue

        if series.dtype == object:
            numeric_series = pd.to_numeric(series, errors="coerce")
            numeric_ratio = numeric_series.notna().mean() if len(series) else 0
            if numeric_ratio >= 0.85:
                df[column] = numeric_series
                continue

            datetime_series = pd.to_datetime(series, errors="coerce")
            datetime_ratio = datetime_series.notna().mean() if len(series) else 0
            if datetime_ratio >= 0.75:
                df[column] = datetime_series
                continue

    return df, warnings


def profile_dataframe(df: pd.DataFrame) -> DatasetProfile:
    numeric_columns = [column for column in df.columns if pd.api.types.is_numeric_dtype(df[column])]
    datetime_columns = [column for column in df.columns if pd.api.types.is_datetime64_any_dtype(df[column])]
    categorical_columns = [
        column for column in df.columns if column not in numeric_columns and column not in datetime_columns
    ]
    return DatasetProfile(
        row_count=int(df.shape[0]),
        column_count=int(df.shape[1]),
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        datetime_columns=datetime_columns,
        warnings=[],
    )


def load_dataframe(source: Any) -> tuple[pd.DataFrame, DatasetProfile]:
    if source is None:
        raise ValueError("No file was provided.")

    if isinstance(source, pd.DataFrame):
        df = source.copy()
    elif isinstance(source, (str, Path)):
        df = pd.read_csv(source)
    elif isinstance(source, bytes):
        df = _read_csv_bytes(source)
    elif hasattr(source, "getvalue"):
        df = _read_csv_bytes(source.getvalue())
    elif hasattr(source, "read"):
        raw_value = source.read()
        if isinstance(raw_value, str):
            raw_value = raw_value.encode("utf-8")
        df = _read_csv_bytes(raw_value)
    else:
        raise ValueError("Unsupported data source.")

    if df.empty:
        raise ValueError("The CSV file is empty.")

    df.columns = dedupe_columns([str(column).strip() for column in df.columns])
    df = df.replace({"": pd.NA, "null": pd.NA, "None": pd.NA})
    df, warnings = _coerce_column_types(df)

    datetime_columns = [column for column in df.columns if pd.api.types.is_datetime64_any_dtype(df[column])]
    if not datetime_columns:
        for column in df.columns:
            if column.lower() in {"date", "month", "week", "day", "timestamp", "time"}:
                converted = pd.to_datetime(df[column], errors="coerce")
                if converted.notna().mean() >= 0.75:
                    df[column] = converted
                    break

    profile = profile_dataframe(df)
    profile.warnings = warnings
    return df, profile


def load_demo_dataframe(path: str | Path) -> tuple[pd.DataFrame, DatasetProfile]:
    return load_dataframe(path)


def build_column_lookup_from_df(df: pd.DataFrame) -> dict[str, str]:
    return build_column_lookup(list(df.columns))


def guess_datetime_column(df: pd.DataFrame) -> str | None:
    for column in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[column]):
            return column
    for column in df.columns:
        if normalize_text(column) in {"date", "month", "time", "week", "day", "timestamp"}:
            return column
    return None
