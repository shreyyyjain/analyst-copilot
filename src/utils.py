from __future__ import annotations

from dataclasses import asdict, is_dataclass
import hashlib
import json
import re
from typing import Any

import pandas as pd


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip().lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def dedupe_columns(columns: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    deduped: list[str] = []
    for column in columns:
        base = str(column).strip()
        count = seen.get(base, 0)
        if count == 0:
            deduped.append(base)
        else:
            deduped.append(f"{base}_{count + 1}")
        seen[base] = count + 1
    return deduped


def build_column_lookup(columns: list[str]) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for column in columns:
        lookup[normalize_text(column)] = column
    return lookup


def dataframe_signature(df: pd.DataFrame) -> str:
    hashed = pd.util.hash_pandas_object(df.fillna("<NA>"), index=True).values.tobytes()
    payload = "|".join([str(df.shape), ",".join(map(str, df.columns))]).encode("utf-8") + hashed
    return hashlib.sha256(payload).hexdigest()


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def json_bytes(payload: Any) -> bytes:
    if is_dataclass(payload):
        payload = asdict(payload)
    return json.dumps(payload, indent=2, default=str).encode("utf-8")


def format_number(value: Any, digits: int = 2) -> str:
    if value is None or value == "":
        return "n/a"
    if isinstance(value, str):
        return value
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        return str(value)
    if abs(numeric_value) >= 1_000_000:
        return f"{numeric_value / 1_000_000:.{digits}f}M"
    if abs(numeric_value) >= 1_000:
        return f"{numeric_value / 1_000:.{digits}f}K"
    if float(numeric_value).is_integer():
        return f"{int(numeric_value):,}"
    return f"{numeric_value:,.{digits}f}"


def format_percent(value: Any, digits: int = 1) -> str:
    try:
        return f"{float(value):.{digits}f}%"
    except (TypeError, ValueError):
        return "n/a"


def format_currency(value: Any) -> str:
    try:
        return f"${float(value):,.0f}"
    except (TypeError, ValueError):
        return "n/a"


def text_summary_from_result(result: Any) -> str:
    summary_lines = [
        f"Question: {getattr(result, 'question', '')}",
        f"Answer: {getattr(result, 'direct_answer', '')}",
        f"Explanation: {getattr(result, 'explanation', '')}",
    ]
    logic = getattr(result, 'logic_used', '')
    if logic:
        summary_lines.append(f"Logic: {logic}")
    return "\n".join(summary_lines)


def safe_tail(df: pd.DataFrame, rows: int = 5) -> pd.DataFrame:
    if df.empty:
        return df
    return df.tail(rows)
