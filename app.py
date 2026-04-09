from __future__ import annotations

import json
import time

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import streamlit as st

from autofe_engine import generate_custom_features
from comparison import compare_pipelines
from feature_selection import select_features
from model import train_models
from utils import (
    analyze_dataset,
    build_model_matrix,
    clean_dataset,
    detect_potential_leakage,
    ensure_results_dir,
    load_dataset,
    save_dataframe_artifact,
    save_json_artifact,
    save_model_artifact,
    validate_target,
)


st.set_page_config(
    page_title="Generic Automated Feature Engineering System",
    page_icon="AI",
    layout="wide",
)

st.markdown(
    """
    <style>
        :root {
            --app-text: #16323c;
            --app-muted: #4b6169;
            --app-card: rgba(255, 255, 255, 0.86);
            --app-border: rgba(24, 48, 63, 0.10);
            --app-accent: #1f7a8c;
        }
        .stApp {
            background:
                radial-gradient(circle at top right, rgba(18, 123, 111, 0.16), transparent 28%),
                radial-gradient(circle at left, rgba(213, 116, 55, 0.14), transparent 22%),
                linear-gradient(135deg, #f7f5ef 0%, #eef3ef 48%, #f7fbfd 100%);
            color: var(--app-text);
        }
        .stApp, .stApp p, .stApp label, .stApp span, .stApp div, .stApp li {
            color: var(--app-text);
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #111827 0%, #1f2937 100%);
        }
        [data-testid="stSidebar"] *,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] span,
        [data-testid="stSidebar"] div,
        [data-testid="stSidebar"] li,
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] h4,
        [data-testid="stSidebar"] h5,
        [data-testid="stSidebar"] h6 {
            color: #f3f4f6 !important;
        }
        [data-testid="stSidebar"] .stMarkdown,
        [data-testid="stSidebar"] .stCaption {
            color: #d1d5db !important;
        }
        [data-testid="stSidebar"] .stCheckbox label,
        [data-testid="stSidebar"] .stRadio label,
        [data-testid="stSidebar"] .stSelectbox label,
        [data-testid="stSidebar"] .stSlider label {
            color: #f9fafb !important;
        }
        [data-testid="stSidebar"] [data-baseweb="checkbox"] {
            color: #f9fafb !important;
        }
        [data-testid="stSidebar"] button,
        [data-testid="stSidebar"] input,
        [data-testid="stSidebar"] textarea {
            color: #f9fafb !important;
        }
        h1, h2, h3, h4, h5, h6 {
            color: var(--app-text) !important;
        }
        .hero-card {
            padding: 1.6rem 1.8rem;
            border-radius: 22px;
            background: var(--app-card);
            border: 1px solid var(--app-border);
            box-shadow: 0 14px 40px rgba(18, 35, 38, 0.08);
            margin-bottom: 1rem;
        }
        .section-title {
            font-size: 1.1rem;
            font-weight: 700;
            color: #12333d;
            margin-bottom: 0.35rem;
        }
        .section-copy {
            color: var(--app-muted);
            font-size: 0.96rem;
        }
        [data-baseweb="tab-list"] {
            gap: 0.4rem;
        }
        [data-baseweb="tab"] {
            background: rgba(255, 255, 255, 0.68);
            border-radius: 999px;
            color: var(--app-text) !important;
            border: 1px solid transparent;
            padding: 0.35rem 0.9rem;
        }
        [data-baseweb="tab"][aria-selected="true"] {
            background: rgba(31, 122, 140, 0.14);
            border-color: rgba(31, 122, 140, 0.22);
        }
        [data-testid="stMetric"] {
            background: var(--app-card);
            border: 1px solid var(--app-border);
            border-radius: 18px;
            padding: 0.75rem 0.9rem;
        }
        [data-testid="stFileUploader"],
        [data-testid="stDataFrame"],
        [data-testid="stAlert"],
        .stSelectbox > div > div,
        .stRadio > div,
        .stDownloadButton > button,
        .stButton > button {
            color: var(--app-text) !important;
        }
        .stSelectbox > div > div,
        .stRadio > div,
        .stTextInput > div > div > input {
            background: rgba(255, 255, 255, 0.9);
        }
        [data-testid="stFileUploaderDropzone"] {
            background: #2b2d38 !important;
            border: 1px solid rgba(22, 50, 60, 0.18) !important;
        }
        [data-testid="stFileUploaderDropzone"] * {
            color: #f3f7f8 !important;
            fill: #f3f7f8 !important;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] span,
        [data-testid="stFileUploaderDropzoneInstructions"] small,
        [data-testid="stFileUploaderDropzone"] small,
        [data-testid="stFileUploaderDropzone"] p {
            color: #d7e4e8 !important;
        }
        [data-testid="stFileUploaderFileName"],
        [data-testid="stFileUploaderFileData"] {
            color: var(--app-text) !important;
        }
        .stDownloadButton > button,
        .stButton > button {
            background: linear-gradient(135deg, #1f7a8c 0%, #155e75 100%);
            color: #ffffff !important;
            border: none;
            border-radius: 12px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def _download_csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def _download_json(payload: dict) -> bytes:
    return json.dumps(payload, indent=2, default=str).encode("utf-8")


def _update_pipeline_progress(progress_bar, stage_box, stage_label: str, progress_value: int) -> None:
    progress_bar.progress(progress_value)
    stage_box.info(f"Current stage: {stage_label}")


def _sample_pipeline_data(df: pd.DataFrame, target_column: str, task_type: str, max_rows: int) -> pd.DataFrame:
    if len(df) <= max_rows:
        return df

    if task_type == "classification":
        grouped_samples = []
        per_class_cap = max(1, max_rows // max(df[target_column].nunique(), 1))
        for _, group in df.groupby(target_column, dropna=False):
            grouped_samples.append(group.sample(n=min(len(group), per_class_cap), random_state=42))
        sampled = pd.concat(grouped_samples).sample(frac=1.0, random_state=42).reset_index(drop=True)
        if sampled[target_column].nunique(dropna=True) < 2:
            return df.sample(n=max_rows, random_state=42).reset_index(drop=True)
        return sampled.head(max_rows).reset_index(drop=True)

    return df.sample(n=max_rows, random_state=42).reset_index(drop=True)


def _performance_insights_text(row_count: int, feature_count: int, fast_mode: bool, include_featuretools: bool) -> list[str]:
    notes = []
    if row_count > 10000:
        notes.append("Large dataset size may slow down preprocessing and model fitting.")
    if feature_count > 150:
        notes.append("Many generated features can increase training and selection time.")
    notes.append("Multiple models and cross-validation add extra computation to every run.")
    if fast_mode:
        notes.append("Fast Mode reduces feature combinations, cross-validation cost, and model complexity.")
    if include_featuretools:
        notes.append("Featuretools comparison adds extra processing time because it generates additional features.")
    return notes


def _plot_confusion_matrix(confusion, class_labels):
    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(confusion, cmap="YlGnBu")
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks(range(len(class_labels)))
    ax.set_yticks(range(len(class_labels)))
    ax.set_xticklabels(class_labels, rotation=45, ha="right")
    ax.set_yticklabels(class_labels)

    for row_index in range(confusion.shape[0]):
        for col_index in range(confusion.shape[1]):
            ax.text(col_index, row_index, confusion[row_index, col_index], ha="center", va="center", color="#17323c")

    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def _plot_regression_predictions(actual_values: pd.Series, predicted_values) -> px.scatter:
    plot_df = pd.DataFrame(
        {
            "Actual": pd.Series(actual_values).reset_index(drop=True),
            "Predicted": pd.Series(predicted_values).reset_index(drop=True),
        }
    )
    return px.scatter(
        plot_df,
        x="Actual",
        y="Predicted",
        color_discrete_sequence=["#1f7a8c"],
        title="Actual vs Predicted",
    )


def _class_balance_summary(target_series: pd.Series) -> dict:
    """Create a compact summary of class balance for UI insights."""
    class_counts = target_series.astype(str).value_counts(dropna=False)
    total = int(class_counts.sum())

    if class_counts.empty or total == 0:
        return {
            "distribution_df": pd.DataFrame(columns=["Class", "Count", "Percentage"]),
            "minority_ratio": None,
            "is_imbalanced": False,
            "message": "Target distribution is unavailable.",
        }

    percentages = (class_counts / total * 100).round(2)
    distribution_df = pd.DataFrame(
        {
            "Class": class_counts.index.astype(str),
            "Count": class_counts.values,
            "Percentage": percentages.values,
        }
    )

    minority_ratio = float(class_counts.min() / class_counts.max()) if class_counts.max() else None
    is_imbalanced = minority_ratio is not None and minority_ratio < 0.5

    if is_imbalanced:
        message = (
            "This target appears imbalanced. Accuracy alone may be misleading, so pay closer attention "
            "to F1-score, precision, and recall."
        )
    else:
        message = "The target distribution looks reasonably balanced for classification."

    return {
        "distribution_df": distribution_df,
        "minority_ratio": minority_ratio,
        "is_imbalanced": is_imbalanced,
        "message": message,
    }


def _build_run_summary(
    dataset_name: str,
    target_column: str,
    comparison_output: dict | None = None,
    trained_output: dict | None = None,
) -> dict:
    """Create a compact run summary for the dashboard."""
    summary = {
        "dataset_name": dataset_name,
        "target_column": target_column,
        "best_pipeline": "Not available",
        "best_model": "Not available",
        "best_accuracy": None,
    }
    if comparison_output and not comparison_output["comparison_table"].empty:
        task_type = comparison_output.get("task_type", "classification")
        sort_column = "R2 Score" if task_type == "regression" else "Accuracy"
        best_row = comparison_output["comparison_table"].sort_values(sort_column, ascending=False).iloc[0]
        summary["best_pipeline"] = str(best_row["Method"])
        summary["best_model"] = str(best_row["Best Model"])
        summary["best_accuracy"] = float(best_row[sort_column])
    elif trained_output and not trained_output["metrics"].empty:
        task_type = trained_output.get("task_type", "classification")
        sort_column = "R2 Score" if task_type == "regression" else "Accuracy"
        best_row = trained_output["metrics"].sort_values(sort_column, ascending=False).iloc[0]
        summary["best_model"] = str(best_row["Model"])
        summary["best_accuracy"] = float(best_row[sort_column])

    return summary


def main():
    st.markdown(
        """
        <div class="hero-card">
            <div class="section-title">Generic Automated Feature Engineering System with Custom Logic, AutoML Pipeline, and Comparative Analysis</div>
            <div class="section-copy">
                Upload any tabular dataset, generate custom engineered features from scratch, train multiple ML models,
                compare feature engineering strategies, and export the processed dataset through a professional dashboard.
            </div>
            <div style="display:flex; gap:0.5rem; flex-wrap:wrap; margin-top:0.9rem;">
                <span style="padding:0.32rem 0.75rem; border-radius:999px; background:rgba(31,122,140,0.12); color:#12333d; font-size:0.85rem; font-weight:600;">Generic Tabular Data</span>
                <span style="padding:0.32rem 0.75rem; border-radius:999px; background:rgba(213,116,55,0.14); color:#12333d; font-size:0.85rem; font-weight:600;">Fast Mode Ready</span>
                <span style="padding:0.32rem 0.75rem; border-radius:999px; background:rgba(18,123,111,0.12); color:#12333d; font-size:0.85rem; font-weight:600;">Classification + Regression</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader("Upload a CSV or Excel dataset", type=["csv", "xlsx", "xls"])
    if uploaded_file is None:
        st.info("Upload a dataset to begin the full AutoML workflow.")
        return

    try:
        raw_df = load_dataset(uploaded_file)
        dataset_name = uploaded_file.name
        if raw_df.empty or raw_df.columns.empty:
            raise ValueError("The uploaded file contains no usable data.")
    except Exception as exc:
        st.error(f"Unable to load dataset: {exc}")
        return

    st.success(f"Dataset loaded successfully with {raw_df.shape[0]} rows and {raw_df.shape[1]} columns.")
    target_options = raw_df.columns.tolist()
    target_column = st.selectbox("Select target column", options=target_options)
    detected_task_type = "classification"

    try:
        detected_task_type = validate_target(raw_df, target_column)
    except Exception as exc:
        st.warning(f"Target validation warning: {exc}")

    st.markdown("### Dataset Snapshot")
    snapshot_col1, snapshot_col2, snapshot_col3, snapshot_col4 = st.columns(4)
    snapshot_col1.metric("Dataset", dataset_name)
    snapshot_col2.metric("Rows", raw_df.shape[0])
    snapshot_col3.metric("Columns", raw_df.shape[1])
    snapshot_col4.metric("Task Type", detected_task_type.title())
    st.caption("Next: review the overview, then move through feature engineering, feature selection, training, and comparison.")

    st.markdown("---")
    st.markdown("## Input Section")
    st.caption("Configure the run before starting the pipeline. The layout below is designed to guide you from setup to results.")

    fast_mode_default = raw_df.shape[0] > 10000 or raw_df.shape[1] > 30
    with st.sidebar:
        st.subheader("Run Settings")
        st.caption("Control speed and comparison depth before starting the pipeline.")
        fast_mode = st.checkbox("Fast Mode", value=fast_mode_default)
        include_featuretools = st.checkbox("Include Featuretools Comparison", value=not fast_mode)
        st.caption("Fast Mode reduces feature combinations, model cost, and comparison work for quicker results.")
        st.markdown("---")
        st.subheader("Performance Notes")
        st.caption("Large datasets, many generated features, and multiple models can increase runtime.")
        st.caption("Featuretools is optional and can be skipped for faster testing.")
        st.markdown("---")
        st.subheader("Workflow Help")
        st.caption("1. Upload or load a dataset.")
        st.caption("2. Select the target column.")
        st.caption("3. Review each tab from overview to comparison.")

    if fast_mode:
        st.info("Fast Mode is active. Results are optimized for speed and may be approximate.")
    else:
        st.success("Full Mode is active. The pipeline will run the complete analysis.")

    if fast_mode and include_featuretools:
        st.warning("Fast Mode is enabled, but Featuretools comparison is still on, so the speed benefit will be smaller.")

    if raw_df.shape[0] > 20000 and not fast_mode:
        st.warning("This is a large dataset. Full Mode may take longer to finish.")
    if raw_df.shape[1] > 50:
        st.warning("This dataset has many columns, so feature engineering and model training may be slower.")

    pipeline_notes = _performance_insights_text(raw_df.shape[0], raw_df.shape[1], fast_mode, include_featuretools)
    if pipeline_notes:
        with st.expander("Why this run may take time"):
            for note in pipeline_notes:
                st.write(f"- {note}")

    st.markdown("---")
    st.subheader("Processing Section")
    pipeline_progress = st.progress(0)
    stage_box = st.empty()
    stage_box.info("Current stage: queued")
    pipeline_started_at = time.perf_counter()
    _update_pipeline_progress(pipeline_progress, stage_box, "Data loading", 10)

    tabs = st.tabs(
        [
            "Data Overview",
            "Feature Engineering",
            "Feature Selection",
            "Model Training",
            "Comparison",
        ]
    )

    with tabs[0]:
        analysis = analyze_dataset(raw_df)
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Rows", analysis["shape"][0])
        col2.metric("Columns", analysis["shape"][1])
        col3.metric("Missing Cells", int(raw_df.isnull().sum().sum()))
        col4.metric("Task Type", detected_task_type.title())

        st.subheader("Dataset Preview")
        st.caption("A quick look at the first rows before cleaning and feature engineering.")
        st.dataframe(analysis["preview"], use_container_width=True)

        st.markdown("---")
        st.caption("These tables help you verify the dataset structure and quality.")
        info_col1, info_col2 = st.columns(2)
        with info_col1:
            st.subheader("Missing Values")
            missing_df = analysis["missing_values"].reset_index()
            missing_df.columns = ["Column", "Missing Count"]
            st.dataframe(missing_df, use_container_width=True)
        with info_col2:
            st.subheader("Data Types")
            dtype_df = analysis["dtypes"].reset_index()
            dtype_df.columns = ["Column", "Data Type"]
            st.dataframe(dtype_df, use_container_width=True)

        st.subheader("Detected Feature Types")
        feature_type_columns = st.columns(4)
        labels = ["numeric", "categorical", "datetime", "text"]
        for container, label in zip(feature_type_columns, labels):
            with container:
                st.markdown(f"**{label.title()}**")
                values = analysis["feature_types"][label]
                st.write(", ".join(map(str, values)) if values else "None detected")

        st.markdown("---")
        st.subheader("Target Distribution Insights")
        st.caption("The target distribution helps explain whether the task is balanced or skewed.")
        try:
            if detected_task_type == "regression":
                regression_target = pd.to_numeric(raw_df[target_column], errors="coerce").dropna()
                summary_stats = regression_target.describe().round(4).rename_axis("Statistic").reset_index(name="Value")

                insight_col1, insight_col2 = st.columns([1.1, 1.9])
                with insight_col1:
                    st.metric("Target Mean", round(float(regression_target.mean()), 4))
                    st.metric("Target Std", round(float(regression_target.std()), 4))
                    st.success("A continuous numeric target was detected, so the pipeline will use regression models and metrics.")

                with insight_col2:
                    st.dataframe(summary_stats, use_container_width=True)
                    distribution_fig = px.histogram(
                        regression_target,
                        nbins=30,
                        title="Target Value Distribution",
                        color_discrete_sequence=["#1f7a8c"],
                    )
                    st.plotly_chart(distribution_fig, use_container_width=True)
            else:
                target_insights = _class_balance_summary(raw_df[target_column].dropna())

                insight_col1, insight_col2 = st.columns([1.2, 1.8])
                with insight_col1:
                    if target_insights["minority_ratio"] is not None:
                        st.metric("Minority / Majority Ratio", round(target_insights["minority_ratio"], 4))
                    st.metric("Number of Classes", int(target_insights["distribution_df"].shape[0]))

                    if target_insights["is_imbalanced"]:
                        st.warning(target_insights["message"])
                    else:
                        st.success(target_insights["message"])

                with insight_col2:
                    st.dataframe(target_insights["distribution_df"], use_container_width=True)

                    distribution_fig = px.bar(
                        target_insights["distribution_df"],
                        x="Class",
                        y="Count",
                        color="Class",
                        text="Count",
                        color_discrete_sequence=px.colors.qualitative.Safe,
                        title="Target Class Distribution",
                    )
                    distribution_fig.update_traces(textposition="outside")
                    st.plotly_chart(distribution_fig, use_container_width=True)
        except Exception as exc:
            st.warning(f"Target distribution insights are unavailable: {exc}")

    selected_feature_info = None
    trained_output = None

    _update_pipeline_progress(pipeline_progress, stage_box, "Feature engineering", 25)
    with st.spinner("Running feature engineering..."):
        try:
            cleaned_df, cleaning_info = clean_dataset(raw_df, protected_columns=[target_column])
            cleaned_df = cleaned_df.loc[cleaned_df[target_column].notna()].reset_index(drop=True)
            cleaned_df = _sample_pipeline_data(
                cleaned_df,
                target_column=target_column,
                task_type=detected_task_type,
                max_rows=5000 if fast_mode else 12000,
            )
            raw_X, y, target_mapping, task_type = build_model_matrix(cleaned_df, target_column)
            custom_feature_df, _ = generate_custom_features(
                cleaned_df.drop(columns=[target_column]),
                fast_mode=fast_mode,
                max_combination_features=3 if fast_mode else None,
                max_categories=10 if fast_mode else None,
            )
            if custom_feature_df.empty:
                custom_feature_df = raw_X.copy()
            raw_leakage_warnings = detect_potential_leakage(target_column, raw_X.columns.tolist())
            custom_leakage_warnings = detect_potential_leakage(target_column, custom_feature_df.columns.tolist())
            pipeline_notes = _performance_insights_text(
                cleaned_df.shape[0],
                custom_feature_df.shape[1],
                fast_mode,
                include_featuretools,
            )
        except Exception as exc:
            st.error(f"Pipeline preparation failed: {exc}")
            return

    _update_pipeline_progress(pipeline_progress, stage_box, "Feature engineering", 45)
    with tabs[1]:
        st.subheader("Cleaning Summary")
        st.caption("This section shows what was removed or transformed before modeling.")
        summary_col1, summary_col2, summary_col3 = st.columns(3)
        summary_col1.metric("Duplicates Removed", cleaning_info["duplicates_removed"])
        summary_col2.metric("Cleaned Rows", cleaned_df.shape[0])
        summary_col3.metric("Engineered Features", custom_feature_df.shape[1])

        st.markdown("---")
        st.subheader("Custom Engineered Dataset")
        st.caption("The preview below shows the generated feature space before feature selection.")
        engineered_preview = custom_feature_df.head(10).copy()
        engineered_preview[target_column] = cleaned_df[target_column].head(10).values
        st.dataframe(engineered_preview, use_container_width=True)

        if raw_leakage_warnings or custom_leakage_warnings:
            st.markdown("---")
            st.subheader("Leakage Guard")
            if raw_leakage_warnings:
                st.warning(
                    "Potentially suspicious raw features detected: "
                    + ", ".join(raw_leakage_warnings[:8])
                    + (" ..." if len(raw_leakage_warnings) > 8 else "")
                )
            if custom_leakage_warnings:
                st.warning(
                    "Potentially suspicious engineered features detected: "
                    + ", ".join(custom_leakage_warnings[:8])
                    + (" ..." if len(custom_leakage_warnings) > 8 else "")
                )
        else:
            st.success("Leakage guard check passed. No suspicious feature names were detected.")

        processed_download = custom_feature_df.copy()
        processed_download[target_column] = cleaned_df[target_column].values
        st.download_button(
            "Download Processed Dataset (CSV)",
            data=_download_csv(processed_download),
            file_name="processed_dataset.csv",
            mime="text/csv",
        )

    _update_pipeline_progress(pipeline_progress, stage_box, "Feature selection", 60)
    with tabs[2]:
        try:
            with st.spinner("Selecting important features..."):
                selected_feature_info = select_features(
                    custom_feature_df,
                    y,
                    task_type=task_type,
                    max_features=min(15 if fast_mode else 25, custom_feature_df.shape[1]),
                )
            st.subheader("Selected Features")
            st.caption("Feature ranking combines mutual information and tree-based importance with safe fallback logic.")
            selected_feature_names = selected_feature_info["selected_features"]
            selected_scores = selected_feature_info["scores"][
                selected_feature_info["scores"]["feature"].isin(selected_feature_names)
            ].head(len(selected_feature_names))
            st.dataframe(selected_scores, use_container_width=True)
            st.caption(f"Showing {len(selected_feature_names)} selected features used for training.")
            st.info(
                f"{len(selected_feature_info['selected_features'])} features selected."
                + (" Fallback ranking was used." if selected_feature_info["fallback_used"] else "")
            )
            if selected_feature_info["errors"]:
                st.warning(" | ".join(selected_feature_info["errors"]))
        except Exception as exc:
            st.error(f"Feature selection failed: {exc}")

    _update_pipeline_progress(pipeline_progress, stage_box, "Model training", 80)
    with tabs[3]:
        dataset_option = st.radio(
            "Choose training representation",
            options=["Custom Engineered Features", "Raw Preprocessed Features"],
            horizontal=True,
        )
        X_for_training = custom_feature_df if dataset_option == "Custom Engineered Features" else raw_X

        try:
            st.caption("The selected representation is used for model fitting and automatic best-model selection.")
            if selected_feature_info and dataset_option == "Custom Engineered Features":
                X_for_training = selected_feature_info["selected_X"]

            with st.spinner("Training models and evaluating metrics..."):
                trained_output = train_models(X_for_training, y, task_type=task_type, fast_mode=fast_mode)
            st.subheader("Model Performance")
            st.caption("Scores below are evaluated on the hold-out test set and cross-validation where applicable.")
            st.dataframe(trained_output["metrics"], use_container_width=True)
            st.success(f"Best model selected automatically: {trained_output['best_model_name']}")

            if task_type == "classification" and "ROC-AUC" in trained_output["metrics"].columns:
                valid_roc_auc = trained_output["metrics"]["ROC-AUC"].dropna()
                if not valid_roc_auc.empty:
                    st.info(
                        f"Binary classification detected. Best ROC-AUC: {round(float(valid_roc_auc.max()), 4)}"
                    )

            try:
                training_target_insights = _class_balance_summary(cleaned_df[target_column].dropna())
                if task_type == "classification" and training_target_insights["is_imbalanced"]:
                    st.warning(
                        "Class imbalance detected in the selected target. Interpret accuracy carefully and rely on "
                        "F1-score, precision, and recall for a fuller picture."
                    )
            except Exception:
                pass

            if task_type == "regression":
                reg_col1, reg_col2 = st.columns(2)
                with reg_col1:
                    r2_fig = px.bar(
                        trained_output["metrics"],
                        x="Model",
                        y="R2 Score",
                        color="Model",
                        title="Regression Performance: R2 Score",
                        color_discrete_sequence=["#1f7a8c", "#d97706", "#2f855a"],
                    )
                    r2_fig.update_layout(yaxis_title="R2 Score", xaxis_title="Model")
                    st.plotly_chart(r2_fig, use_container_width=True)
                with reg_col2:
                    rmse_fig = px.bar(
                        trained_output["metrics"],
                        x="Model",
                        y="RMSE",
                        color="Model",
                        title="Regression Performance: RMSE (Lower is Better)",
                        color_discrete_sequence=["#1f7a8c", "#d97706", "#2f855a"],
                    )
                    rmse_fig.update_layout(yaxis_title="RMSE", xaxis_title="Model")
                    st.plotly_chart(rmse_fig, use_container_width=True)
            else:
                chart_metrics = ["Accuracy", "F1 Score"]
                if "ROC-AUC" in trained_output["metrics"].columns and not trained_output["metrics"]["ROC-AUC"].dropna().empty:
                    chart_metrics.append("ROC-AUC")
                chart_df = trained_output["metrics"][["Model", *chart_metrics]].melt(
                    id_vars="Model",
                    value_vars=chart_metrics,
                    var_name="Metric",
                    value_name="Score",
                )
                fig = px.bar(
                    chart_df,
                    x="Model",
                    y="Score",
                    color="Metric",
                    barmode="group",
                    color_discrete_sequence=["#1f7a8c", "#d97706", "#2f855a"],
                    title="Model Performance Comparison",
                )
                fig.update_layout(yaxis_title="Score", xaxis_title="Model")
                st.plotly_chart(fig, use_container_width=True)

            importance_df = trained_output["feature_importance"].head(15)
            if not importance_df.empty:
                st.subheader("Feature Importance")
                st.caption("The bar chart below highlights the strongest features used by the best-performing model.")
                importance_fig = px.bar(
                    importance_df.sort_values("importance"),
                    x="importance",
                    y="feature",
                    orientation="h",
                    color="importance",
                    color_continuous_scale="Tealgrn",
                    title="Top Feature Importances",
                )
                importance_fig.update_layout(xaxis_title="Importance", yaxis_title="Feature")
                st.plotly_chart(importance_fig, use_container_width=True)

            if task_type == "classification":
                st.subheader("Confusion Matrix")
                st.caption("This plot shows how the best model classifies the hold-out test set.")
                class_labels = [target_mapping[index] for index in sorted(target_mapping.keys())]
                cm_fig = _plot_confusion_matrix(trained_output["confusion_matrix"], class_labels)
                st.pyplot(cm_fig)
            else:
                st.subheader("Prediction Diagnostics")
                st.caption("Actual vs predicted values help judge fit quality and error spread.")
                regression_fig = _plot_regression_predictions(
                    trained_output["y_test"],
                    trained_output["predictions"],
                )
                st.plotly_chart(regression_fig, use_container_width=True)

            st.markdown("---")
            st.subheader("Export Training Artifacts")
            st.caption("These files mirror the results shown in the dashboard and can be reused for reporting.")
            try:
                ensure_results_dir()
                metrics_path = save_dataframe_artifact(trained_output["metrics"], "model_metrics.csv")
                importance_path = save_dataframe_artifact(
                    trained_output["feature_importance"],
                    "feature_importance.csv",
                )
                model_path = save_model_artifact(trained_output["best_model"], "best_model.joblib")
                training_summary = {
                    "best_model_name": trained_output["best_model_name"],
                    "target_column": target_column,
                    "task_type": task_type,
                    "training_dataset": dataset_option,
                    "selected_feature_count": int(X_for_training.shape[1]),
                    "metrics": trained_output["metrics"].to_dict(orient="records"),
                    "best_roc_auc": (
                        float(trained_output["metrics"]["ROC-AUC"].dropna().max())
                        if task_type == "classification"
                        and "ROC-AUC" in trained_output["metrics"].columns
                        and not trained_output["metrics"]["ROC-AUC"].dropna().empty
                        else None
                    ),
                    "saved_model_path": model_path,
                }
                summary_path = save_json_artifact(training_summary, "training_summary.json")

                st.caption(
                    f"Saved artifacts to `results/`: {metrics_path}, {importance_path}, {model_path}, {summary_path}"
                )

                export_col1, export_col2, export_col3, export_col4 = st.columns(4)
                export_col1.download_button(
                    "Download Metrics CSV",
                    data=_download_csv(trained_output["metrics"]),
                    file_name="model_metrics.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
                export_col2.download_button(
                    "Download Importance CSV",
                    data=_download_csv(trained_output["feature_importance"]),
                    file_name="feature_importance.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
                export_col3.download_button(
                    "Download Training Summary JSON",
                    data=_download_json(training_summary),
                    file_name="training_summary.json",
                    mime="application/json",
                    use_container_width=True,
                )
                with open(model_path, "rb") as model_file:
                    export_col4.download_button(
                        "Download Best Model",
                        data=model_file.read(),
                        file_name="best_model.joblib",
                        mime="application/octet-stream",
                        use_container_width=True,
                    )
            except Exception as export_exc:
                st.warning(f"Training artifact export failed: {export_exc}")
        except Exception as exc:
            st.error(f"Model training failed: {exc}")

    _update_pipeline_progress(pipeline_progress, stage_box, "Comparison", 95)
    with tabs[4]:
        try:
            with st.spinner("Running pipeline comparison..."):
                comparison_output = compare_pipelines(
                    raw_df,
                    target_column,
                    fast_mode=fast_mode,
                    include_featuretools=include_featuretools,
                )
            comparison_task_type = comparison_output.get("task_type", task_type)
            run_summary = _build_run_summary(
                dataset_name=dataset_name,
                target_column=target_column,
                comparison_output=comparison_output,
                trained_output=trained_output,
            )

            st.markdown("---")
            st.subheader("Run Summary")
            st.caption("This summary highlights the dataset context and the strongest performing pipeline.")
            summary_col1, summary_col2, summary_col3, summary_col4, summary_col5 = st.columns(5)
            summary_col1.metric("Dataset", run_summary["dataset_name"])
            summary_col2.metric("Target", run_summary["target_column"])
            summary_col3.metric("Best Pipeline", run_summary["best_pipeline"])
            summary_col4.metric("Best Model", run_summary["best_model"])
            summary_col5.metric(
                "Best Score",
                round(run_summary["best_accuracy"], 4) if run_summary["best_accuracy"] is not None else "N/A",
            )
            st.subheader("Pipeline Comparison")
            st.caption("The comparison table uses the task-aware primary metric for each pipeline.")
            st.dataframe(comparison_output["comparison_table"], use_container_width=True)

            y_metric = "R2 Score" if comparison_task_type == "regression" else "Accuracy"

            st.markdown("---")
            st.caption("The chart below highlights which pipeline performed best for the selected metric.")
            comparison_fig = px.bar(
                comparison_output["comparison_table"],
                x="Method",
                y=y_metric,
                color="Method",
                text=y_metric,
                color_discrete_sequence=["#1f7a8c", "#d97706", "#2f855a"],
                title=f"{y_metric} Comparison Across Pipelines",
            )
            comparison_fig.update_layout(yaxis_title=y_metric, xaxis_title="Method")
            comparison_fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
            st.plotly_chart(comparison_fig, use_container_width=True)

            ft_status = comparison_output["comparison_table"].loc[
                comparison_output["comparison_table"]["Method"] == "Featuretools", "Status"
            ]
            if not ft_status.empty and ft_status.iloc[0] != "Success":
                st.warning(ft_status.iloc[0])

            for method_key, label in [
                ("raw", "Raw Dataset"),
                ("custom", "Custom Auto Feature Engineering"),
                ("featuretools", "Featuretools"),
            ]:
                detail = comparison_output["details"].get(method_key)
                if detail and detail.get("leakage_warnings"):
                    warnings_preview = ", ".join(detail["leakage_warnings"][:6])
                    suffix = " ..." if len(detail["leakage_warnings"]) > 6 else ""
                    st.warning(f"{label}: suspicious feature names detected -> {warnings_preview}{suffix}")

            st.markdown("---")
            st.subheader("Performance Insights")
            st.caption("These notes explain whether the engineered features helped relative to the raw baseline.")

            # Summarize the most important comparison outcomes without changing the pipeline itself.
            try:
                comparison_df = comparison_output["comparison_table"].copy()

                raw_row = comparison_df.loc[comparison_df["Method"] == "Raw Dataset"]
                custom_row = comparison_df.loc[comparison_df["Method"] == "Custom Auto Feature Engineering"]

                score_column = "R2 Score" if comparison_task_type == "regression" else "Accuracy"
                improvement_label = "Improvement vs Raw (R2)" if comparison_task_type == "regression" else "Improvement vs Raw"
                secondary_metric_column = "RMSE" if comparison_task_type == "regression" else "F1 Score"

                raw_accuracy = float(raw_row[score_column].iloc[0]) if not raw_row.empty else None
                custom_accuracy = float(custom_row[score_column].iloc[0]) if not custom_row.empty else None
                raw_secondary = float(raw_row[secondary_metric_column].iloc[0]) if not raw_row.empty else None
                custom_secondary = float(custom_row[secondary_metric_column].iloc[0]) if not custom_row.empty else None

                best_row = comparison_df.sort_values(score_column, ascending=False).iloc[0]
                best_model = str(best_row["Best Model"])
                best_accuracy = float(best_row[score_column])

                improvement = None
                if raw_accuracy is not None and custom_accuracy is not None:
                    improvement = custom_accuracy - raw_accuracy

                secondary_improvement = None
                if raw_secondary is not None and custom_secondary is not None:
                    secondary_improvement = raw_secondary - custom_secondary if comparison_task_type == "regression" else custom_secondary - raw_secondary

                metric_col1, metric_col2, metric_col3 = st.columns(3)
                metric_col1.metric("Best Model", best_model)
                metric_col2.metric("Best Score", round(best_accuracy, 4))
                metric_col3.metric(
                    improvement_label,
                    round(improvement, 4) if improvement is not None else "N/A",
                )

                # Interpret whether custom feature engineering improved the baseline result.
                if improvement is not None:
                    if custom_accuracy > raw_accuracy:
                        if comparison_task_type == "regression":
                            st.success(f"Improvement over raw dataset (R2 gain): {round(improvement, 4)}")
                            if secondary_improvement is not None:
                                st.metric("RMSE Reduction", round(secondary_improvement, 4))
                            if secondary_improvement is not None and secondary_improvement > 0:
                                st.info(
                                    "Custom Auto Feature Engineering improves the regression baseline, with higher R2 and lower RMSE indicating better fit and lower prediction error."
                                )
                            else:
                                st.info(
                                    "Custom Auto Feature Engineering improves R2 over the regression baseline, although RMSE should also be reviewed to confirm error reduction."
                                )
                        else:
                            st.success(f"Improvement over raw dataset: {round(improvement, 4)}")
                            st.info(
                                "Custom Auto Feature Engineering shows improved performance over the baseline (raw dataset), indicating that generated features enhance predictive power."
                            )
                    else:
                        if comparison_task_type == "regression" and secondary_improvement is not None and secondary_improvement > 0:
                            st.warning(
                                "Custom feature engineering increased R2 less effectively than the baseline ranking suggests, but it still reduced RMSE. Review both metrics together for regression tasks."
                            )
                        else:
                            st.warning("Custom feature engineering did not improve performance for this dataset.")
                else:
                    st.warning("Improvement could not be calculated because comparison values were unavailable.")
            except Exception as insight_exc:
                st.warning(f"Performance insights could not be generated: {insight_exc}")

            st.markdown("---")
            st.subheader("Export Comparison Artifacts")
            st.caption("Download the comparison table and summary for your report or presentation.")
            try:
                ensure_results_dir()
                comparison_path = save_dataframe_artifact(
                    comparison_output["comparison_table"],
                    "pipeline_comparison.csv",
                )

                comparison_summary = {
                    "target_column": target_column,
                    "task_type": comparison_task_type,
                    "comparison_results": comparison_output["comparison_table"].to_dict(orient="records"),
                    "cleaning_info": comparison_output.get("cleaning_info", {}),
                }
                comparison_summary_path = save_json_artifact(
                    comparison_summary,
                    "comparison_summary.json",
                )

                st.caption(
                    f"Saved artifacts to `results/`: {comparison_path}, {comparison_summary_path}"
                )

                artifact_col1, artifact_col2 = st.columns(2)
                artifact_col1.download_button(
                    "Download Comparison CSV",
                    data=_download_csv(comparison_output["comparison_table"]),
                    file_name="pipeline_comparison.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
                artifact_col2.download_button(
                    "Download Comparison JSON",
                    data=_download_json(comparison_summary),
                    file_name="comparison_summary.json",
                    mime="application/json",
                    use_container_width=True,
                )
            except Exception as export_exc:
                st.warning(f"Comparison artifact export failed: {export_exc}")
        except Exception as exc:
            st.error(f"Comparison module failed: {exc}")

    pipeline_progress.progress(100)
    stage_box.success("Pipeline complete")
    elapsed_seconds = time.perf_counter() - pipeline_started_at

    st.markdown("---")
    st.subheader("Results Section")
    result_col1, result_col2, result_col3 = st.columns(3)
    result_col1.metric("Execution Time", f"{elapsed_seconds:.2f} sec")
    result_col2.metric("Mode", "Fast Mode" if fast_mode else "Full Mode")
    result_col3.metric("Featuretools", "Included" if include_featuretools else "Skipped")
    st.caption("The summary above captures the overall runtime and the main execution mode settings used for this session.")

    if fast_mode:
        st.info("Fast Mode was used, so feature generation, validation, and comparison were intentionally lighter for speed.")
    else:
        st.success("Full Mode was used, so the pipeline ran the complete feature engineering and evaluation flow.")

    if pipeline_notes:
        with st.expander("System performance insights"):
            for note in pipeline_notes:
                st.write(f"- {note}")


if __name__ == "__main__":
    main()

