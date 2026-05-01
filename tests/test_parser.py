from pathlib import Path

import pandas as pd

from src.loader import load_demo_dataframe
from src.question_parser import parse_question
from src.question_suggestions import generate_suggested_questions


DEMO_PATH = Path(__file__).resolve().parents[1] / "data" / "demo_data.csv"


def test_parser_detects_trend_question():
    df, _ = load_demo_dataframe(DEMO_PATH)
    parsed = parse_question("What is the monthly revenue trend?", df)
    assert parsed.intent == "trend"
    assert parsed.metric_column == "revenue"
    assert parsed.time_column == "month"


def test_parser_detects_ranking_and_limit():
    df, _ = load_demo_dataframe(DEMO_PATH)
    parsed = parse_question("Show the top 5 channels by profit.", df)
    assert parsed.intent == "ranking"
    assert parsed.metric_column == "profit"
    assert parsed.limit == 5


def test_parser_detects_filter_clause():
    df, _ = load_demo_dataframe(DEMO_PATH)
    parsed = parse_question("Filter to North region and summarize customers by product.", df)
    assert parsed.intent in {"filter", "grouping"}
    assert any(filter_clause.value == "North" for filter_clause in parsed.filters)
    assert parsed.metric_column == "customers"
    assert parsed.dimension_column == "product"
    assert parsed.grouping_dimension_column == "product"


def test_parser_treats_ambiguous_filter_text_as_grouping():
    df = pd.DataFrame(
        {
            "age": [19, 25, 31],
            "children": [0, 2, 1],
            "sex": ["female", "male", "female"],
        }
    )
    parsed = parse_question("Filter to number of children and summarize by age", df)
    assert parsed.intent == "grouping"
    assert parsed.metric_column == "children"
    assert parsed.dimension_column == "age"
    assert parsed.ambiguous_filter_text is True
    assert parsed.filters == []


def test_parser_prefers_explicit_numeric_grouping_dimension():
    df = pd.DataFrame(
        {
            "age": [19, 25, 31],
            "children": [0, 2, 1],
            "sex": ["female", "male", "female"],
        }
    )
    parsed = parse_question("Summarize children by age", df)
    assert parsed.intent == "grouping"
    assert parsed.metric_column == "children"
    assert parsed.dimension_column == "age"


def test_parser_keeps_real_numeric_filter():
    df = pd.DataFrame(
        {
            "age": [19, 25, 31],
            "children": [0, 2, 1],
            "sex": ["female", "male", "female"],
        }
    )
    parsed = parse_question("Show children for age above 20", df)
    assert parsed.intent == "filter"
    assert any(filter_clause.column == "age" and filter_clause.operator == ">" for filter_clause in parsed.filters)


def test_generate_suggested_questions_uses_existing_columns_only():
    from src.loader import DatasetProfile

    profile = DatasetProfile(
        row_count=3,
        column_count=3,
        numeric_columns=["children", "age"],
        categorical_columns=["sex"],
        datetime_columns=[],
        warnings=[],
    )
    suggestions = generate_suggested_questions(profile)
    joined = " ".join(suggestions).lower()
    assert "children" in joined
    assert "age" in joined
    assert "sex" in joined
