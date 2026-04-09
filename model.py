from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    roc_auc_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
    from xgboost import XGBRegressor
except Exception:  # pragma: no cover - optional dependency
    XGBClassifier = None
    XGBRegressor = None


def _build_models(task_type: str = "classification", random_state: int = 42, fast_mode: bool = False) -> Dict[str, object]:
    clf_trees = 120 if fast_mode else 300
    xgb_trees = 80 if fast_mode else 250
    if task_type == "regression":
        models: Dict[str, object] = {
            "Linear Regression": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("regressor", LinearRegression()),
                ]
            ),
            "Random Forest Regressor": RandomForestRegressor(
                n_estimators=clf_trees,
                max_depth=None,
                random_state=random_state,
                n_jobs=-1,
            ),
        }

        if XGBRegressor is not None:
            models["XGBoost Regressor"] = XGBRegressor(
                n_estimators=xgb_trees,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                eval_metric="rmse",
                random_state=random_state,
            )
        return models

    models = {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(max_iter=2000, random_state=random_state)),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=clf_trees,
            max_depth=None,
            random_state=random_state,
            n_jobs=-1,
            class_weight="balanced_subsample",
        ),
    }

    if XGBClassifier is not None:
        models["XGBoost"] = XGBClassifier(
            n_estimators=xgb_trees,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="mlogloss",
            random_state=random_state,
        )

    return models


def _safe_cv_score(
    model,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    task_type: str = "classification",
    fast_mode: bool = False,
) -> Optional[float]:
    class_counts = y_train.value_counts()
    try:
        if task_type == "regression":
            n_splits = max(2, min(3 if fast_mode else 5, len(X_train)))
            if len(X_train) < 2:
                return None
            cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)
            return float(cross_val_score(model, X_train, y_train, cv=cv, scoring="r2").mean())

        if class_counts.empty or class_counts.min() < 2:
            return None
        n_splits = max(2, min(3 if fast_mode else 5, int(class_counts.min())))
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        return float(cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy").mean())
    except Exception:
        return None


def _extract_feature_importance(model, feature_names) -> pd.DataFrame:
    estimator = model
    if hasattr(model, "named_steps"):
        estimator = model.named_steps.get("classifier", model.named_steps.get("regressor", model))

    importances = None
    if hasattr(estimator, "feature_importances_"):
        importances = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        coefficients = estimator.coef_
        importances = np.abs(coefficients) if np.ndim(coefficients) == 1 else np.mean(np.abs(coefficients), axis=0)

    if importances is None:
        return pd.DataFrame(columns=["feature", "importance"])

    importance_df = pd.DataFrame({"feature": feature_names, "importance": importances})
    return importance_df.sort_values("importance", ascending=False).reset_index(drop=True)


def _evaluate_models_on_split(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    task_type: str = "classification",
    fast_mode: bool = False,
    random_state: int = 42,
) -> Dict[str, object]:
    model_results = []
    trained_models: Dict[str, object] = {}
    best_model_name = None
    best_model = None
    best_predictions = None
    best_accuracy = -np.inf

    for model_name, model in _build_models(task_type=task_type, random_state=random_state, fast_mode=fast_mode).items():
        try:
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)

            if task_type == "regression":
                rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
                result = {
                    "Model": model_name,
                    "R2 Score": r2_score(y_test, predictions),
                    "MAE": mean_absolute_error(y_test, predictions),
                    "RMSE": rmse,
                    "CV R2": _safe_cv_score(model, X_train, y_train, task_type=task_type, fast_mode=fast_mode),
                }
                score_for_ranking = result["R2 Score"]
            else:
                estimator = model.named_steps["classifier"] if hasattr(model, "named_steps") else model
                roc_auc = None
                if y_train.nunique() == 2:
                    try:
                        if hasattr(model, "predict_proba"):
                            probabilities = model.predict_proba(X_test)[:, 1]
                            roc_auc = roc_auc_score(y_test, probabilities)
                        elif hasattr(estimator, "predict_proba"):
                            probabilities = estimator.predict_proba(X_test)[:, 1]
                            roc_auc = roc_auc_score(y_test, probabilities)
                    except Exception:
                        roc_auc = None

                result = {
                    "Model": model_name,
                    "Accuracy": accuracy_score(y_test, predictions),
                    "Precision": precision_score(y_test, predictions, average="weighted", zero_division=0),
                    "Recall": recall_score(y_test, predictions, average="weighted", zero_division=0),
                    "F1 Score": f1_score(y_test, predictions, average="weighted", zero_division=0),
                    "ROC-AUC": roc_auc,
                    "CV Accuracy": _safe_cv_score(model, X_train, y_train, task_type=task_type, fast_mode=fast_mode),
                }
                score_for_ranking = result["Accuracy"]
            model_results.append(result)
            trained_models[model_name] = model

            if score_for_ranking > best_accuracy:
                best_accuracy = score_for_ranking
                best_model_name = model_name
                best_model = model
                best_predictions = predictions
        except Exception as exc:
            model_results.append(
                {
                    "Model": model_name,
                    **(
                        {
                            "R2 Score": float("-inf"),
                            "MAE": None,
                            "RMSE": None,
                            "CV R2": None,
                        }
                        if task_type == "regression"
                        else {
                            "Accuracy": 0.0,
                            "Precision": 0.0,
                            "Recall": 0.0,
                            "F1 Score": 0.0,
                            "ROC-AUC": None,
                            "CV Accuracy": None,
                        }
                    ),
                    "Error": str(exc),
                }
            )

    if best_model is None or best_predictions is None or best_model_name is None:
        raise ValueError("All models failed during training. Please review the dataset and selected target.")

    sort_column = "R2 Score" if task_type == "regression" else "Accuracy"
    metrics_df = pd.DataFrame(model_results).sort_values(sort_column, ascending=False).reset_index(drop=True)
    confusion = None if task_type == "regression" else confusion_matrix(y_test, best_predictions)
    importance_df = _extract_feature_importance(best_model, X_train.columns)

    return {
        "metrics": metrics_df,
        "best_model_name": best_model_name,
        "best_model": best_model,
        "feature_importance": importance_df,
        "confusion_matrix": confusion,
        "X_test": X_test,
        "y_test": y_test,
        "predictions": best_predictions,
        "trained_models": trained_models,
        "task_type": task_type,
    }


def train_models_on_split(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    task_type: str = "classification",
    fast_mode: bool = False,
    random_state: int = 42,
) -> Dict[str, object]:
    """Train and evaluate models on a predefined split to avoid leakage."""
    if X_train is None or X_test is None or X_train.empty or X_test.empty:
        raise ValueError("Training or test features are empty.")
    if y_train.nunique() < 2:
        raise ValueError("Training target must contain at least two distinct values.")

    X_train_safe = X_train.replace([np.inf, -np.inf], 0).fillna(0)
    X_test_safe = X_test.replace([np.inf, -np.inf], 0).fillna(0)
    return _evaluate_models_on_split(
        X_train_safe,
        X_test_safe,
        y_train,
        y_test,
        task_type=task_type,
        fast_mode=fast_mode,
        random_state=random_state,
    )


def train_models(
    X: pd.DataFrame,
    y: pd.Series,
    task_type: str = "classification",
    fast_mode: bool = False,
    random_state: int = 42,
    test_size: float = 0.2,
) -> Dict[str, object]:
    if X is None or X.empty:
        raise ValueError("Feature matrix is empty. Model training cannot proceed.")
    if y.nunique() < 2:
        raise ValueError("Target must contain at least two distinct values.")
    if len(X) < 10:
        raise ValueError("Dataset is too small for reliable training. Please use at least 10 rows.")

    X_safe = X.replace([np.inf, -np.inf], 0).fillna(0)
    stratify = y if task_type == "classification" and y.value_counts().min() >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X_safe,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    return _evaluate_models_on_split(
        X_train,
        X_test,
        y_train,
        y_test,
        task_type=task_type,
        fast_mode=fast_mode,
        random_state=random_state,
    )
