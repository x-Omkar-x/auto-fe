from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from utils import detect_feature_types


@dataclass
class AutoFeatureEngineer:
    max_combination_features: int = 6
    max_categories: int = 20
    fast_mode: bool = False
    fitted_columns_: List[str] = field(default_factory=list)
    categorical_levels_: Dict[str, List[str]] = field(default_factory=dict)

    def fit(self, df: pd.DataFrame) -> "AutoFeatureEngineer":
        feature_types = detect_feature_types(df)
        for column in feature_types["categorical"]:
            values = df[column].astype(str).fillna("Unknown").value_counts().head(self.max_categories)
            self.categorical_levels_[column] = sorted(values.index.tolist())
        self.fitted_columns_ = self.transform(df).columns.tolist()
        return self

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        self.fit(df)
        return self.transform(df)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        feature_types = detect_feature_types(df)
        engineered = pd.DataFrame(index=df.index)

        numeric_block = self._numeric_features(df, feature_types["numeric"])
        categorical_block = self._categorical_features(df, feature_types["categorical"])
        datetime_block = self._datetime_features(df, feature_types["datetime"])
        text_block = self._text_features(df, feature_types["text"])

        for block in [numeric_block, categorical_block, datetime_block, text_block]:
            if not block.empty:
                engineered = pd.concat([engineered, block], axis=1)

        engineered = engineered.replace([np.inf, -np.inf], 0).fillna(0)

        if self.fitted_columns_:
            engineered = engineered.reindex(columns=self.fitted_columns_, fill_value=0)

        return engineered.loc[:, ~engineered.columns.duplicated()]

    def _numeric_features(self, df: pd.DataFrame, numeric_columns: List[str]) -> pd.DataFrame:
        block = pd.DataFrame(index=df.index)
        numeric_df = pd.DataFrame(index=df.index)

        for column in numeric_columns:
            series = pd.to_numeric(df[column], errors="coerce").fillna(0.0)
            numeric_df[column] = series
            block[column] = series
            block[f"{column}_square"] = series ** 2
            block[f"{column}_sqrt"] = np.sqrt(np.clip(series, a_min=0, a_max=None))
            block[f"{column}_log"] = np.sign(series) * np.log1p(np.abs(series))

        limited_columns = numeric_df.columns[: self.max_combination_features]
        if self.fast_mode:
            limited_columns = limited_columns[: min(3, len(limited_columns))]
        for left, right in combinations(limited_columns, 2):
            left_series = numeric_df[left]
            right_series = numeric_df[right]
            block[f"{left}_plus_{right}"] = left_series + right_series
            block[f"{left}_times_{right}"] = left_series * right_series
            safe_divisor = right_series.replace(0, np.nan)
            block[f"{left}_div_{right}"] = (left_series / safe_divisor).replace([np.inf, -np.inf], np.nan).fillna(0)

        return block

    def _categorical_features(self, df: pd.DataFrame, categorical_columns: List[str]) -> pd.DataFrame:
        block = pd.DataFrame(index=df.index)
        for column in categorical_columns:
            values = df[column].astype(str).fillna("Unknown")
            levels = self.categorical_levels_.get(column)
            if levels is None:
                levels = sorted(values.value_counts().head(self.max_categories).index.tolist())
            for level in levels:
                safe_level = self._sanitize_name(level)
                block[f"{column}_is_{safe_level}"] = (values == level).astype(int)
            block[f"{column}_known_flag"] = (values != "Unknown").astype(int)
        return block

    def _datetime_features(self, df: pd.DataFrame, datetime_columns: List[str]) -> pd.DataFrame:
        block = pd.DataFrame(index=df.index)
        for column in datetime_columns:
            values = pd.to_datetime(df[column], errors="coerce", infer_datetime_format=True)
            block[f"{column}_year"] = values.dt.year.fillna(0).astype(int)
            block[f"{column}_month"] = values.dt.month.fillna(0).astype(int)
            block[f"{column}_day"] = values.dt.day.fillna(0).astype(int)
            block[f"{column}_dayofweek"] = values.dt.dayofweek.fillna(0).astype(int)
        return block

    def _text_features(self, df: pd.DataFrame, text_columns: List[str]) -> pd.DataFrame:
        block = pd.DataFrame(index=df.index)
        for column in text_columns:
            values = df[column].astype(str).fillna("")
            block[f"{column}_char_count"] = values.str.len().fillna(0).astype(float)
            block[f"{column}_word_count"] = values.str.split().str.len().fillna(0).astype(float)
            block[f"{column}_unique_word_count"] = values.apply(
                lambda text: float(len(set(text.split()))) if isinstance(text, str) else 0.0
            )
        return block

    @staticmethod
    def _sanitize_name(value: str) -> str:
        cleaned = "".join(character if character.isalnum() else "_" for character in str(value))
        while "__" in cleaned:
            cleaned = cleaned.replace("__", "_")
        return cleaned.strip("_") or "category"


def generate_custom_features(
    df: pd.DataFrame,
    fast_mode: bool = False,
    max_combination_features: int | None = None,
    max_categories: int | None = None,
) -> Tuple[pd.DataFrame, AutoFeatureEngineer]:
    engine = AutoFeatureEngineer(
        fast_mode=fast_mode,
        max_combination_features=max_combination_features if max_combination_features is not None else (3 if fast_mode else 6),
        max_categories=max_categories if max_categories is not None else (10 if fast_mode else 20),
    )
    transformed = engine.fit_transform(df)
    if transformed.empty:
        transformed = pd.DataFrame(index=df.index)
    return transformed, engine
