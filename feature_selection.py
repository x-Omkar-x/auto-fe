from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression


def select_features(
    X: pd.DataFrame,
    y: pd.Series,
    task_type: str = "classification",
    max_features: int = 20,
    random_state: int = 42,
) -> Dict[str, object]:
    if X is None or X.empty:
        raise ValueError("Feature matrix is empty. Feature selection cannot be performed.")
    if y.nunique() < 2:
        raise ValueError("Target must contain at least two distinct values for feature selection.")

    X_safe = X.replace([np.inf, -np.inf], 0).fillna(0)
    if X_safe.shape[1] == 0:
        raise ValueError("No usable features are available for feature selection.")

    mutual_scores = np.zeros(X_safe.shape[1], dtype=float)
    rf_scores = np.zeros(X_safe.shape[1], dtype=float)
    errors = []

    try:
        if task_type == "regression":
            mutual_scores = mutual_info_regression(X_safe, y, random_state=random_state)
        else:
            mutual_scores = mutual_info_classif(X_safe, y, random_state=random_state)
    except Exception as exc:
        errors.append(f"Mutual information failed: {exc}")

    try:
        if task_type == "regression":
            rf_model = RandomForestRegressor(
                n_estimators=250,
                random_state=random_state,
                n_jobs=-1,
            )
        else:
            rf_model = RandomForestClassifier(
                n_estimators=250,
                random_state=random_state,
                n_jobs=-1,
                class_weight="balanced_subsample",
            )
        rf_model.fit(X_safe, y)
        rf_scores = rf_model.feature_importances_
    except Exception as exc:
        errors.append(f"Random Forest importance failed: {exc}")

    scores = pd.DataFrame(
        {
            "feature": X_safe.columns,
            "mutual_information": mutual_scores,
            "random_forest_importance": rf_scores,
        }
    )

    for score_column in ["mutual_information", "random_forest_importance"]:
        column_max = scores[score_column].max()
        if column_max > 0:
            scores[score_column] = scores[score_column] / column_max

    scores["combined_score"] = scores["mutual_information"] + scores["random_forest_importance"]
    scores = scores.sort_values("combined_score", ascending=False).reset_index(drop=True)

    selected = scores[scores["combined_score"] > 0]["feature"].tolist()
    if not selected:
        selected = scores.head(min(max_features, len(scores)))["feature"].tolist()

    selected = selected[: min(max_features, len(selected))]
    if not selected:
        selected = X_safe.columns[: min(max_features, X_safe.shape[1])].tolist()

    selected_X = X_safe[selected].copy()
    return {
        "selected_features": selected,
        "selected_X": selected_X,
        "scores": scores,
        "fallback_used": bool((scores["combined_score"] <= 0).all()),
        "errors": errors,
    }
