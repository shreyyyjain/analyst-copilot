from pathlib import Path

import pandas as pd

from src.analysis import analyze_question
from src.charts import create_chart
from src.loader import load_demo_dataframe
from src.question_parser import parse_question


DEMO_PATH = Path(__file__).resolve().parents[1] / "data" / "demo_data.csv"


def test_analysis_trend_result_is_supported():
    df, _ = load_demo_dataframe(DEMO_PATH)
    parsed = parse_question("What is the monthly revenue trend?", df)
    result = analyze_question(df, parsed)
    assert result.supported is True
    assert result.intent == "trend"
    assert result.chart_type == "line"
    assert not result.chart_data.empty


def test_analysis_ranking_returns_table_and_chart():
    df, _ = load_demo_dataframe(DEMO_PATH)
    parsed = parse_question("Show the top 5 channels by profit.", df)
    result = analyze_question(df, parsed)
    assert result.supported is True
    assert result.chart_type == "bar"
    assert not result.table_data.empty
    assert "profit" in result.table_data.columns


def test_analysis_handles_unsupported_question_gracefully():
    df, _ = load_demo_dataframe(DEMO_PATH)
    parsed = parse_question("Tell me something interesting about this data.", df)
    result = analyze_question(df, parsed)
    assert result.supported is False
    assert result.direct_answer
    assert result.explanation


def test_analysis_filter_grouping_returns_product_breakdown():
    df, _ = load_demo_dataframe(DEMO_PATH)
    parsed = parse_question("Filter to North region and summarize customers by product.", df)
    result = analyze_question(df, parsed)
    assert result.supported is True
    assert result.chart_type == "bar"
    assert not result.table_data.empty
    assert "product" in result.table_data.columns
    assert len(result.table_data["product"].unique()) > 1


def test_correlation_chart_renders_without_statsmodels_dependency():
    df, _ = load_demo_dataframe(DEMO_PATH)
    parsed = parse_question("What is the relationship between revenue and profit?", df)
    result = analyze_question(df, parsed)
    figure = create_chart(result)
    assert result.supported is True
    assert result.chart_type == "scatter"
    assert figure is not None


def test_analysis_grouping_on_uploaded_style_prompt_returns_age_breakdown():
    df = pd.DataFrame(
        {
            "age": [19, 25, 25, 31],
            "children": [0, 2, 1, 1],
            "sex": ["female", "male", "female", "male"],
        }
    )
    parsed = parse_question("Filter to number of children and summarize by age", df)
    result = analyze_question(df, parsed)
    assert result.supported is True
    assert result.chart_type == "bar"
    assert "age" in result.table_data.columns
    assert "children" in result.table_data.columns


def test_analysis_group_by_age_without_metric_counts_records():
    df = pd.DataFrame(
        {
            "age": [19, 25, 25, 31],
            "children": [0, 2, 1, 1],
            "sex": ["female", "male", "female", "male"],
        }
    )
    parsed = parse_question("Group by age", df)
    result = analyze_question(df, parsed)
    assert result.supported is True
    assert result.chart_type == "bar"
    assert "count" in result.table_data.columns
