from __future__ import annotations

import json
from io import BytesIO, StringIO
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd


def load_dataset(uploaded_file) -> pd.DataFrame:
    """Load CSV or Excel files with defensive checks."""
    if uploaded_file is None:
        raise ValueError("No file was uploaded.")

    file_name = uploaded_file.name.lower()
    file_bytes = uploaded_file.getvalue()
    if not file_bytes:
        raise ValueError("The uploaded file is empty.")

    try:
        if file_name.endswith(".csv"):
            return pd.read_csv(StringIO(file_bytes.decode("utf-8", errors="ignore")))
        if file_name.endswith((".xlsx", ".xls")):
            return pd.read_excel(BytesIO(file_bytes))
    except Exception as exc:
        raise ValueError(f"Failed to read the file: {exc}") from exc

    raise ValueError("Unsupported file format. Please upload a CSV or Excel file.")


def _try_parse_datetime(series: pd.Series) -> bool:
    if series.dtype.kind == "M":
        return True
    if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
        return False
    non_null = series.dropna().astype(str)
    if non_null.empty:
        return False
    sample = non_null.head(min(50, len(non_null)))
    parsed = pd.to_datetime(sample, errors="coerce", infer_datetime_format=True)
    return parsed.notna().mean() >= 0.6


def detect_feature_types(df: pd.DataFrame) -> Dict[str, List[str]]:
    feature_types = {"numeric": [], "categorical": [], "datetime": [], "text": []}

    for column in df.columns:
        series = df[column]
        if pd.api.types.is_numeric_dtype(series):
            feature_types["numeric"].append(column)
            continue

        if _try_parse_datetime(series):
            feature_types["datetime"].append(column)
            continue

        nunique = series.nunique(dropna=True)
        avg_len = series.dropna().astype(str).str.len().mean() if series.notna().any() else 0

        if avg_len > 25 or nunique > max(20, int(len(series) * 0.3)):
            feature_types["text"].append(column)
        else:
            feature_types["categorical"].append(column)

    return feature_types


def analyze_dataset(df: pd.DataFrame) -> Dict[str, object]:
    feature_types = detect_feature_types(df)
    return {
        "preview": df.head(10),
        "shape": df.shape,
        "missing_values": df.isnull().sum().sort_values(ascending=False),
        "dtypes": df.dtypes.astype(str),
        "feature_types": feature_types,
    }


def clean_dataset(
    df: pd.DataFrame,
    protected_columns: List[str] | None = None,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    if df.empty:
        raise ValueError("The dataset has no rows.")

    cleaned = df.copy()
    protected_columns = protected_columns or []
    original_rows = len(cleaned)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    duplicates_removed = original_rows - len(cleaned)

    feature_types = detect_feature_types(cleaned)

    for column in feature_types["datetime"]:
        if column in protected_columns:
            continue
        cleaned[column] = pd.to_datetime(cleaned[column], errors="coerce", infer_datetime_format=True)
        if cleaned[column].isna().all():
            cleaned[column] = pd.NaT
        else:
            mode_value = cleaned[column].mode(dropna=True)
            fill_value = mode_value.iloc[0] if not mode_value.empty else cleaned[column].dropna().iloc[0]
            cleaned[column] = cleaned[column].fillna(fill_value)

    for column in feature_types["numeric"]:
        if column in protected_columns:
            continue
        series = pd.to_numeric(cleaned[column], errors="coerce")
        fill_value = series.mean() if series.notna().any() else 0.0
        cleaned[column] = series.fillna(fill_value)

    for column in feature_types["categorical"]:
        if column in protected_columns:
            continue
        cleaned[column] = cleaned[column].astype("object").where(cleaned[column].notna(), "Unknown")

    for column in feature_types["text"]:
        if column in protected_columns:
            continue
        cleaned[column] = cleaned[column].astype("object").where(cleaned[column].notna(), "")

    return cleaned, {"duplicates_removed": duplicates_removed}


def infer_task_type(target: pd.Series) -> str:
    """Infer whether the target is for classification or regression."""
    non_null_target = target.dropna()
    if non_null_target.empty:
        raise ValueError("Target column contains only missing values.")

    if pd.api.types.is_numeric_dtype(non_null_target):
        unique_count = non_null_target.nunique()
        unique_ratio = unique_count / max(len(non_null_target), 1)

        # Integer-like low-cardinality targets are usually classification labels.
        if pd.api.types.is_integer_dtype(non_null_target) and unique_count <= max(10, int(len(non_null_target) * 0.05)):
            return "classification"
        if unique_count <= 12 and unique_ratio <= 0.1:
            return "classification"
        return "regression"

    return "classification"


def validate_target(df: pd.DataFrame, target_column: str, task_type: str | None = None) -> str:
    if target_column not in df.columns:
        raise ValueError("Selected target column does not exist in the dataset.")
    if df[target_column].dropna().empty:
        raise ValueError("Target column contains only missing values.")
    inferred_task_type = task_type or infer_task_type(df[target_column])
    if df[target_column].nunique(dropna=True) < 2:
        raise ValueError("Target column must contain at least two distinct values.")
    return inferred_task_type


def encode_target(target: pd.Series) -> Tuple[pd.Series, Dict[int, str]]:
    labels = target.astype(str).fillna("Unknown")
    classes = sorted(labels.unique().tolist())
    reverse_mapping = {label: idx for idx, label in enumerate(classes)}
    mapping = {idx: label for label, idx in reverse_mapping.items()}
    encoded = labels.map(reverse_mapping)
    return encoded.astype(int), mapping


def _coerce_feature_blocks(df: pd.DataFrame) -> pd.DataFrame:
    transformed = pd.DataFrame(index=df.index)
    feature_types = detect_feature_types(df)

    for column in feature_types["numeric"]:
        transformed[column] = pd.to_numeric(df[column], errors="coerce").fillna(0.0)

    for column in feature_types["datetime"]:
        dates = pd.to_datetime(df[column], errors="coerce", infer_datetime_format=True)
        transformed[f"{column}_year"] = dates.dt.year.fillna(0).astype(int)
        transformed[f"{column}_month"] = dates.dt.month.fillna(0).astype(int)
        transformed[f"{column}_day"] = dates.dt.day.fillna(0).astype(int)

    for column in feature_types["categorical"]:
        series = df[column].astype(str).fillna("Unknown")
        categories = sorted(series.unique().tolist())
        for category in categories:
            safe_name = _sanitize_name(f"{column}_{category}")
            transformed[safe_name] = (series == category).astype(int)

    for column in feature_types["text"]:
        text_series = df[column].astype(str).fillna("")
        transformed[f"{column}_char_count"] = text_series.str.len().fillna(0).astype(float)
        transformed[f"{column}_word_count"] = text_series.str.split().str.len().fillna(0).astype(float)

    return transformed.loc[:, ~transformed.columns.duplicated()]


def build_model_matrix(df: pd.DataFrame, target_column: str) -> Tuple[pd.DataFrame, pd.Series, Dict[int, str], str]:
    task_type = validate_target(df, target_column)
    usable_df = df.loc[df[target_column].notna()].copy()
    if usable_df.empty:
        raise ValueError("No rows remain after removing missing target values.")

    features = usable_df.drop(columns=[target_column])
    target = usable_df[target_column]
    X = _coerce_feature_blocks(features)
    if X.empty:
        raise ValueError("No usable features were found after preprocessing.")
    if task_type == "classification":
        y, target_mapping = encode_target(target)
    else:
        y = pd.to_numeric(target, errors="coerce")
        usable_mask = y.notna()
        if not usable_mask.any():
            raise ValueError("Regression target could not be converted to numeric values.")
        X = X.loc[usable_mask].reset_index(drop=True)
        y = y.loc[usable_mask].reset_index(drop=True)
        target_mapping = {}
    return X.replace([np.inf, -np.inf], 0).fillna(0), y, target_mapping, task_type


def detect_potential_leakage(target_column: str, feature_columns: List[str]) -> List[str]:
    """Flag suspicious feature names that may be derived from the target."""
    target_normalized = _sanitize_name(target_column).lower()
    target_tokens = {token for token in target_normalized.split("_") if token}

    suspicious_features: List[str] = []
    for feature_name in feature_columns:
        feature_normalized = _sanitize_name(feature_name).lower()
        feature_tokens = {token for token in feature_normalized.split("_") if token}

        exact_match = feature_normalized == target_normalized
        prefixed_match = feature_normalized.startswith(f"{target_normalized}_")
        suffixed_match = feature_normalized.endswith(f"_{target_normalized}")
        token_overlap = bool(target_tokens) and target_tokens.issubset(feature_tokens)

        if exact_match or prefixed_match or suffixed_match or token_overlap:
            suspicious_features.append(feature_name)

    return suspicious_features


def ensure_results_dir() -> Path:
    """Create a local results directory for exported artifacts."""
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    return results_dir


def save_dataframe_artifact(df: pd.DataFrame, file_name: str) -> str:
    """Persist a dataframe to the results directory and return the saved path."""
    results_dir = ensure_results_dir()
    output_path = results_dir / file_name
    df.to_csv(output_path, index=False)
    return str(output_path)


def save_json_artifact(payload: Dict[str, object], file_name: str) -> str:
    """Persist a JSON summary to the results directory and return the saved path."""
    results_dir = ensure_results_dir()
    output_path = results_dir / file_name
    with output_path.open("w", encoding="utf-8") as file_pointer:
        json.dump(payload, file_pointer, indent=2, default=str)
    return str(output_path)


def save_model_artifact(model, file_name: str) -> str:
    """Persist a trained model artifact and return the saved path."""
    results_dir = ensure_results_dir()
    output_path = results_dir / file_name
    joblib.dump(model, output_path)
    return str(output_path)


def _sanitize_name(value: str) -> str:
    cleaned = "".join(character if character.isalnum() else "_" for character in str(value))
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_") or "feature"
