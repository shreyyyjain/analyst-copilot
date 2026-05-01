from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.analysis import AnalysisResult, analyze_question, compute_data_health
from src.charts import create_chart
from src.config import get_gemini_api_key
from src.loader import DatasetProfile, load_dataframe, load_demo_dataframe
from src.question_parser import parse_question
from src.question_suggestions import generate_suggested_questions
from src.utils import dataframe_signature, dataframe_to_csv_bytes, json_bytes, text_summary_from_result

try:
    from src.explain import get_gemini_status, rewrite_with_gemini
except ImportError:
    from src.explain import rewrite_with_gemini

    def get_gemini_status(api_key: str | None):
        rewrite_status = rewrite_with_gemini("", "", "", api_key)
        return rewrite_status


APP_TITLE = "Analyst Copilot"
APP_SUBTITLE = "A lightweight analytics assistant for CSV exploration, interview demos, and portfolio storytelling."
DEMO_PATH = Path(__file__).resolve().parent / "data" / "demo_data.csv"


st.set_page_config(page_title=APP_TITLE, page_icon="📊", layout="wide", initial_sidebar_state="expanded")


def _load_demo_cached() -> tuple[pd.DataFrame, DatasetProfile]:
    return load_demo_dataframe(DEMO_PATH)


@st.cache_data(show_spinner=False)
def cached_demo_dataframe() -> tuple[pd.DataFrame, DatasetProfile]:
    return _load_demo_cached()


def _render_metric_card(column, label: str, value: str, detail: str | None = None) -> None:
    with column:
        st.markdown(
            f"""
            <div style="padding: 1rem 1.1rem; border-radius: 16px; background: linear-gradient(180deg, rgba(102,217,255,0.10), rgba(255,255,255,0.03)); border: 1px solid rgba(102,217,255,0.18);">
                <div style="font-size: 0.82rem; opacity: 0.75; margin-bottom: 0.25rem;">{label}</div>
                <div style="font-size: 1.35rem; font-weight: 700; line-height: 1.2;">{value}</div>
                <div style="font-size: 0.82rem; opacity: 0.8; margin-top: 0.25rem;">{detail or ''}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


@st.cache_data(show_spinner=False)
def cached_uploaded_dataframe_data(file_bytes: bytes) -> tuple[pd.DataFrame, DatasetProfile]:
    return load_dataframe(file_bytes)


def _get_dataset() -> tuple[pd.DataFrame | None, DatasetProfile | None, str]:
    uploaded_file = st.session_state.get("uploaded_file_data")
    demo_requested = st.session_state.get("demo_requested", False)

    if uploaded_file is not None:
        try:
            df, profile = cached_uploaded_dataframe_data(uploaded_file)
            return df, profile, "uploaded"
        except Exception as exc:
            st.error(f"Could not load the uploaded file: {exc}")
            return None, None, "error"

    if demo_requested or "dataset_source" not in st.session_state:
        df, profile = cached_demo_dataframe()
        st.session_state["dataset_source"] = "demo"
        return df, profile, "demo"

    return None, None, "empty"


def _render_dataset_summary(profile: DatasetProfile) -> None:
    st.subheader("Dataset Overview")
    columns = st.columns(4)
    _render_metric_card(columns[0], "Rows", f"{profile.row_count:,}", "records loaded")
    _render_metric_card(columns[1], "Columns", f"{profile.column_count:,}", "fields available")
    _render_metric_card(columns[2], "Numeric fields", f"{len(profile.numeric_columns):,}", ", ".join(profile.numeric_columns[:2]) if profile.numeric_columns else "none detected")
    _render_metric_card(columns[3], "Date fields", f"{len(profile.datetime_columns):,}", ", ".join(profile.datetime_columns[:2]) if profile.datetime_columns else "none detected")


def _render_data_health_panel(df: pd.DataFrame) -> None:
    metrics = compute_data_health(df)
    with st.expander("Data health", expanded=False):
        columns = st.columns(4)
        _render_metric_card(columns[0], "Missing cells", f"{metrics['missing_cells']:,}", f"{metrics['missing_pct']:.1f}% of all values")
        _render_metric_card(columns[1], "Duplicate rows", f"{metrics['duplicate_rows']:,}", "exact duplicates")
        _render_metric_card(columns[2], "Outlier rows", f"{metrics['outlier_rows']:,}", "numeric IQR rule")
        _render_metric_card(columns[3], "Completeness", f"{max(0.0, 100 - metrics['missing_pct']):.1f}%", "non-missing")
        st.caption("These checks are lightweight heuristics to flag missing values and potential outliers.")


def _render_question_box() -> str:
    if "question" not in st.session_state:
        st.session_state["question"] = ""
    return st.text_input(
        "Ask a question about the data",
        key="question",
        placeholder="Example: Compare charges by smoker status",
    )


def _set_demo_question(question: str) -> None:
    st.session_state["question"] = question


def _analysis_to_text(result: AnalysisResult) -> str:
    return text_summary_from_result(result)


def _render_schema_panel(profile: DatasetProfile) -> None:
    with st.expander("Available columns", expanded=True):
        st.write(f"Numeric: {', '.join(profile.numeric_columns) if profile.numeric_columns else 'None'}")
        st.write(f"Categorical: {', '.join(profile.categorical_columns) if profile.categorical_columns else 'None'}")
        st.write(f"Date: {', '.join(profile.datetime_columns) if profile.datetime_columns else 'None'}")


def _render_suggested_questions(profile: DatasetProfile) -> None:
    suggestions = generate_suggested_questions(profile)
    if not suggestions:
        return
    st.caption("Suggested questions for this dataset")
    suggestion_columns = st.columns(2)
    for index, suggestion in enumerate(suggestions):
        with suggestion_columns[index % 2]:
            if st.button(suggestion, key=f"suggestion_{index}", use_container_width=True):
                _set_demo_question(suggestion)
                st.rerun()


def main() -> None:
    gemini_api_key = get_gemini_api_key()
    gemini_status = get_gemini_status(gemini_api_key)

    st.markdown(
        """
        <style>
            .block-container { padding-top: 1.2rem; }
            [data-testid="stMetric"] { background: rgba(255,255,255,0.03); border-radius: 14px; padding: 0.8rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title(APP_TITLE)
    st.caption(APP_SUBTITLE)

    with st.sidebar:
        st.header("Upload")
        uploaded_file = st.file_uploader(
            "Upload a CSV file",
            type=["csv"],
            help="Upload a business dataset to analyze with natural language questions.",
        )
        if st.button("Load demo dataset", use_container_width=True):
            st.session_state["demo_requested"] = True
            st.session_state["uploaded_file_data"] = None
            st.rerun()

        if uploaded_file is not None:
            st.session_state["uploaded_file_data"] = uploaded_file.getvalue()

        st.divider()
        st.header("Optional Gemini")
        use_gemini = st.toggle(
            "Use Gemini rewrite when available",
            value=False,
            disabled=not gemini_status.available or not gemini_status.configured,
        )
        if gemini_status.available and gemini_status.configured:
            st.caption("Gemini can provide a clearer, business-friendly summary.")
        elif not gemini_status.available:
            st.warning(gemini_status.message)
        else:
            st.warning("Configure `GEMINI_API_KEY` in Streamlit secrets to enable Gemini rewrites.")

    df, profile, source = _get_dataset()
    if df is None or profile is None:
        st.info("Load the demo dataset or upload your own CSV to begin.")
        st.stop()

    if source == "demo":
        st.success("Demo dataset loaded.")
    elif source == "uploaded":
        st.success("Uploaded dataset loaded.")

    _render_dataset_summary(profile)
    _render_data_health_panel(df)

    st.divider()
    st.subheader("Ask a Question")
    _render_schema_panel(profile)
    _render_suggested_questions(profile)

    question = _render_question_box()
    run_analysis = st.button("Analyze", type="primary")

    if not run_analysis and "analysis_result" not in st.session_state:
        st.info("Pick a demo question or write your own question, then click Analyze.")

    if run_analysis or "analysis_result" in st.session_state:
        if run_analysis:
            st.session_state.pop("gemini_status_message", None)
            st.session_state.pop("gemini_status_detail", None)
            parsed = parse_question(question, df)
            result = analyze_question(df, parsed)
            if use_gemini:
                rewrite = rewrite_with_gemini(question, result.direct_answer, result.explanation, gemini_api_key)
                st.session_state["gemini_status_message"] = rewrite.message
                st.session_state["gemini_status_detail"] = rewrite.error_detail
                if rewrite.success and rewrite.rewritten_text:
                    result.explanation = rewrite.rewritten_text
            st.session_state["analysis_result"] = result
            st.session_state["analysis_signature"] = dataframe_signature(df)
        result = st.session_state["analysis_result"]

        gemini_message = st.session_state.get("gemini_status_message")
        gemini_detail = st.session_state.get("gemini_status_detail")
        if use_gemini and gemini_message and gemini_message != "Gemini rewrite applied.":
            st.warning(gemini_message)
            if gemini_detail:
                with st.expander("Gemini error details"):
                    st.code(gemini_detail)

        st.divider()
        st.subheader("Results")
        answer_color = "success" if result.supported else "warning"
        getattr(st, answer_color)(result.direct_answer)

        metric_count = len(result.summary_metrics)
        metric_columns = st.columns(3 if metric_count >= 3 else max(1, metric_count))
        for index, metric in enumerate(result.summary_metrics[: len(metric_columns)]):
            _render_metric_card(metric_columns[index], metric.label, metric.value, metric.detail)

        st.divider()
        st.subheader("Charts")
        show_full_distribution = False
        if result.chart_type == "bar" and "count" in result.table_data.columns:
            show_full_distribution = st.toggle("Show full distribution in chart", value=False)
        try:
            chart_data_override = None
            if show_full_distribution:
                chart_data_override = result.table_data.copy()
            chart = create_chart(result, chart_data_override=chart_data_override)
            if chart is not None:
                st.plotly_chart(chart, use_container_width=True)
            else:
                st.info("No chart was generated for this response.")
        except Exception as exc:
            st.warning(f"Chart rendering failed, but the analysis result is still available: {exc}")

        st.divider()
        st.subheader("Summary")
        st.write(result.explanation)

        with st.expander("Show analysis logic"):
            st.code(result.logic_used)
            if result.notes:
                st.write("Notes:")
                st.write(result.notes)
            if result.filters_applied:
                st.write("Applied filters:")
                st.write(result.filters_applied)

        if not result.table_data.empty:
            st.subheader("Result Table")
            table_filter = st.text_input("Filter table rows", key="table_filter", placeholder="Type to filter rows")
            table_data = result.table_data
            if table_filter:
                mask = table_data.astype(str).apply(
                    lambda row: row.str.contains(table_filter, case=False, na=False).any(),
                    axis=1,
                )
                table_data = table_data[mask]
            st.dataframe(table_data, use_container_width=True)

        st.subheader("Export")
        export_columns = st.columns(3)
        with export_columns[0]:
            st.download_button(
                "Download summary text",
                data=_analysis_to_text(result),
                file_name="analyst_copilot_summary.txt",
                mime="text/plain",
                use_container_width=True,
            )
        with export_columns[1]:
            st.download_button(
                "Download summary JSON",
                data=json_bytes(result.to_summary_dict()),
                file_name="analyst_copilot_summary.json",
                mime="application/json",
                use_container_width=True,
            )
        with export_columns[2]:
            export_df = result.table_data if not result.table_data.empty else pd.DataFrame([result.to_summary_dict()])
            st.download_button(
                "Download result CSV",
                data=dataframe_to_csv_bytes(export_df),
                file_name="analyst_copilot_result.csv",
                mime="text/csv",
                use_container_width=True,
            )

        st.caption("Built for fast portfolio demos: deterministic analysis first, optional AI only for rewriting the explanation.")


if __name__ == "__main__":
    main()
