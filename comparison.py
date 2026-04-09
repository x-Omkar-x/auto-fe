from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from autofe_engine import generate_custom_features
from feature_selection import select_features
from model import train_models_on_split
from utils import build_model_matrix, clean_dataset, detect_feature_types, detect_potential_leakage, infer_task_type

try:
    import featuretools as ft
except Exception:  # pragma: no cover - optional dependency
    ft = None


def _evaluate_pipeline(X: pd.DataFrame, y: pd.Series, task_type: str, fast_mode: bool = False) -> Dict[str, object]:
    if X is None or X.empty:
        raise ValueError("Pipeline features are empty.")

    X_safe = X.replace([np.inf, -np.inf], 0).fillna(0)
    stratify = y if task_type == "classification" and y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X_safe,
        y,
        test_size=0.2,
        random_state=42,
        stratify=stratify,
    )

    # Feature selection is fitted on training data only, then applied to test data.
    selected = select_features(
        X_train,
        y_train,
        task_type=task_type,
        max_features=min(15 if fast_mode else 25, X_train.shape[1]),
    ) if X_train.shape[1] > 1 else {
        "selected_X": X_train,
        "selected_features": X_train.columns.tolist(),
        "scores": pd.DataFrame(),
        "fallback_used": False,
        "errors": [],
    }

    selected_columns = selected["selected_features"]
    X_train_selected = X_train[selected_columns].copy()
    X_test_selected = X_test.reindex(columns=selected_columns, fill_value=0).copy()

    trained = train_models_on_split(
        X_train_selected,
        X_test_selected,
        y_train,
        y_test,
        task_type=task_type,
        random_state=42,
    )
    best_row = trained["metrics"].iloc[0].to_dict()
    result = {
        "best_model": str(best_row.get("Model", "Unknown")),
        "details": trained,
        "selection": selected,
        "task_type": task_type,
    }
    if task_type == "regression":
        result["primary_score"] = float(best_row.get("R2 Score", 0.0))
        result["secondary_score"] = float(best_row.get("RMSE", 0.0))
    else:
        result["primary_score"] = float(best_row.get("Accuracy", 0.0))
        result["secondary_score"] = float(best_row.get("F1 Score", 0.0))
    return result


def _featuretools_features(df: pd.DataFrame, target_column: str) -> pd.DataFrame:
    if ft is None:
        raise ImportError("featuretools is not installed.")

    feature_frame = df.drop(columns=[target_column], errors="ignore").copy()
    if feature_frame.empty:
        raise ValueError("No predictor columns remain after removing the target column.")

    working = feature_frame.reset_index(drop=True)
    working["record_id"] = range(len(working))

    feature_types = detect_feature_types(working.drop(columns=["record_id"], errors="ignore"))
    for column in feature_types["datetime"]:
        working[column] = pd.to_datetime(working[column], errors="coerce")

    entity_set = ft.EntitySet(id="generic_automl_project")
    entity_set = entity_set.add_dataframe(
        dataframe_name="records",
        dataframe=working,
        index="record_id",
    )

    feature_matrix, _ = ft.dfs(
        entityset=entity_set,
        target_dataframe_name="records",
        trans_primitives=["add_numeric", "multiply_numeric", "divide_numeric", "month", "day", "year"],
        max_depth=1,
        verbose=False,
    )

    feature_matrix = feature_matrix.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], 0).fillna(0)
    feature_matrix = feature_matrix.loc[:, ~feature_matrix.columns.duplicated()]
    if "record_id" in feature_matrix.columns:
        feature_matrix = feature_matrix.drop(columns=["record_id"])
    if feature_matrix.empty:
        raise ValueError("Featuretools did not generate any numeric features.")
    return feature_matrix


def _sample_for_comparison(df: pd.DataFrame, target_column: str, task_type: str, fast_mode: bool) -> pd.DataFrame:
    if not fast_mode or len(df) <= 4000:
        return df.reset_index(drop=True)

    sample_size = 4000 if len(df) > 4000 else len(df)
    if task_type == "classification":
        grouped_samples = []
        per_class_cap = max(1, sample_size // max(df[target_column].nunique(), 1))
        for _, group in df.groupby(target_column, dropna=False):
            grouped_samples.append(group.sample(n=min(len(group), per_class_cap), random_state=42))
        sampled = pd.concat(grouped_samples).sample(frac=1.0, random_state=42).reset_index(drop=True)
        if sampled[target_column].nunique(dropna=True) < 2:
            return df.sample(n=sample_size, random_state=42).reset_index(drop=True)
        return sampled.head(sample_size).reset_index(drop=True)

    return df.sample(n=sample_size, random_state=42).reset_index(drop=True)


def compare_pipelines(
    df: pd.DataFrame,
    target_column: str,
    fast_mode: bool = False,
    include_featuretools: bool = True,
) -> Dict[str, object]:
    cleaned_df, cleaning_info = clean_dataset(df, protected_columns=[target_column])
    cleaned_df = cleaned_df.loc[cleaned_df[target_column].notna()].reset_index(drop=True)
    task_type_hint = infer_task_type(cleaned_df[target_column])
    cleaned_df = _sample_for_comparison(cleaned_df, target_column, task_type_hint, fast_mode)
    raw_X, y, target_mapping, task_type = build_model_matrix(cleaned_df, target_column)

    comparison_rows: List[Dict[str, object]] = []
    details: Dict[str, Optional[Dict[str, object]]] = {}

    raw_result = _evaluate_pipeline(raw_X, y, task_type=task_type, fast_mode=fast_mode)
    raw_leakage = detect_potential_leakage(target_column, raw_X.columns.tolist())
    comparison_rows.append(
        {
            "Method": "Raw Dataset",
            **(
                {"R2 Score": raw_result["primary_score"], "RMSE": raw_result["secondary_score"]}
                if task_type == "regression"
                else {"Accuracy": raw_result["primary_score"], "F1 Score": raw_result["secondary_score"]}
            ),
            "Best Model": raw_result["best_model"],
            "Status": "Warning: Potential leakage detected" if raw_leakage else "Success",
        }
    )
    raw_result["leakage_warnings"] = raw_leakage
    details["raw"] = raw_result

    feature_frame = cleaned_df.drop(columns=[target_column])
    custom_features, _ = generate_custom_features(
        feature_frame,
        fast_mode=fast_mode,
    )
    if custom_features.empty:
        custom_features = raw_X.copy()

    custom_result = _evaluate_pipeline(custom_features, y, task_type=task_type, fast_mode=fast_mode)
    custom_leakage = detect_potential_leakage(target_column, custom_features.columns.tolist())
    comparison_rows.append(
        {
            "Method": "Custom Auto Feature Engineering",
            **(
                {"R2 Score": custom_result["primary_score"], "RMSE": custom_result["secondary_score"]}
                if task_type == "regression"
                else {"Accuracy": custom_result["primary_score"], "F1 Score": custom_result["secondary_score"]}
            ),
            "Best Model": custom_result["best_model"],
            "Status": "Warning: Potential leakage detected" if custom_leakage else "Success",
        }
    )
    custom_result["leakage_warnings"] = custom_leakage
    details["custom"] = custom_result

    if include_featuretools:
        try:
            ft_features = _featuretools_features(cleaned_df, target_column)
            ft_result = _evaluate_pipeline(ft_features, y, task_type=task_type, fast_mode=fast_mode)
            ft_leakage = detect_potential_leakage(target_column, ft_features.columns.tolist())
            comparison_rows.append(
                {
                    "Method": "Featuretools",
                    **(
                        {"R2 Score": ft_result["primary_score"], "RMSE": ft_result["secondary_score"]}
                        if task_type == "regression"
                        else {"Accuracy": ft_result["primary_score"], "F1 Score": ft_result["secondary_score"]}
                    ),
                    "Best Model": ft_result["best_model"],
                    "Status": "Warning: Potential leakage detected" if ft_leakage else "Success",
                }
            )
            ft_result["leakage_warnings"] = ft_leakage
            details["featuretools"] = ft_result
        except Exception as exc:
            comparison_rows.append(
                {
                    "Method": "Featuretools",
                    **(
                        {"R2 Score": np.nan, "RMSE": np.nan}
                        if task_type == "regression"
                        else {"Accuracy": 0.0, "F1 Score": 0.0}
                    ),
                    "Best Model": "N/A",
                    "Status": f"Unavailable: {exc}",
                }
            )
            details["featuretools"] = None
    else:
        comparison_rows.append(
            {
                "Method": "Featuretools",
                **(
                    {"R2 Score": np.nan, "RMSE": np.nan}
                    if task_type == "regression"
                    else {"Accuracy": np.nan, "F1 Score": np.nan}
                ),
                "Best Model": "Skipped",
                "Status": "Skipped by user",
            }
        )
        details["featuretools"] = None

    sort_column = "R2 Score" if task_type == "regression" else "Accuracy"
    comparison_df = pd.DataFrame(comparison_rows).sort_values(sort_column, ascending=False).reset_index(drop=True)
    return {
        "comparison_table": comparison_df,
        "details": details,
        "cleaning_info": cleaning_info,
        "target_mapping": target_mapping,
        "task_type": task_type,
    }
