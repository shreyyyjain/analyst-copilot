from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .analysis import AnalysisResult


def create_chart(result: AnalysisResult, chart_data_override: pd.DataFrame | None = None) -> go.Figure | None:
    chart_data = chart_data_override if chart_data_override is not None else result.chart_data
    if chart_data.empty or not result.chart_type:
        return None

    df = chart_data.copy()
    if result.chart_type == "line":
        columns = list(df.columns)
        if len(columns) < 2:
            return None
        return px.line(df, x=columns[0], y=columns[1], markers=True, title=result.chart_title)

    if result.chart_type == "bar":
        columns = list(df.columns)
        if len(columns) < 2:
            return None
        return px.bar(df, x=columns[0], y=columns[1], title=result.chart_title, text_auto=True)

    if result.chart_type == "scatter":
        columns = list(df.columns)
        if len(columns) < 2:
            return None
        figure = px.scatter(df, x=columns[0], y=columns[1], title=result.chart_title)
        x_values = pd.to_numeric(df[columns[0]], errors="coerce")
        y_values = pd.to_numeric(df[columns[1]], errors="coerce")
        valid_mask = x_values.notna() & y_values.notna()
        if valid_mask.sum() >= 2:
            try:
                slope, intercept = np.polyfit(x_values[valid_mask], y_values[valid_mask], 1)
                x_line = np.linspace(x_values[valid_mask].min(), x_values[valid_mask].max(), 100)
                y_line = slope * x_line + intercept
                figure.add_trace(
                    go.Scatter(
                        x=x_line,
                        y=y_line,
                        mode="lines",
                        name="Trend",
                        line={"dash": "dash"},
                    )
                )
            except Exception:
                pass
        return figure

    return None
