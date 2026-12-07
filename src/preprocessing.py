"""Leakage-free data cleaning, chronological splitting, and preprocessing."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, RobustScaler, StandardScaler

if __package__ in (None, ""):
    _PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)

from src.data_loader import POLLUTANT_COLS, TARGET_COL, get_entity_col


def assign_aqi_bucket(aqi_values: pd.Series | np.ndarray) -> pd.Series:
    """Map continuous AQI values to official CPCB 6-tier AQI_Bucket labels."""
    s = pd.Series(aqi_values, copy=False)
    bins = [-np.inf, 50.0, 100.0, 200.0, 300.0, 400.0, np.inf]
    labels = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
    result = pd.cut(s, bins=bins, labels=labels, right=True)
    return result.astype("object").where(s.notna(), other=np.nan)


def clean_air_quality_data(
    df: pd.DataFrame,
    entity_col: Optional[str] = None,
    drop_missing_target: bool = True,
    missing_col_threshold: float = 0.60,
    interpolate_within_entity: bool = True,
    max_interp_gap: int = 3,
    remove_negative: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Clean raw air quality records without leaking future test information.

    Note: Short-gap interpolation is bounded by `max_interp_gap` and executed
    strictly within each entity chronologically. Any remaining missing feature
    values are imputed using training-fold statistics in `AirQualityPreprocessor`.
    """
    cleaned = df.copy()
    if entity_col is None:
        entity_col = get_entity_col(cleaned)

    if "Timestamp" not in cleaned.columns:
        time_col = "Datetime" if "Datetime" in cleaned.columns else "Date"
        cleaned["Timestamp"] = pd.to_datetime(cleaned[time_col], errors="coerce")

    cleaned = cleaned.dropna(subset=["Timestamp"])
    cleaned = cleaned.sort_values([entity_col, "Timestamp"]).reset_index(drop=True)

    exact_dups = int(cleaned.duplicated().sum())
    if exact_dups > 0:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    key_dups = int(cleaned.duplicated(subset=[entity_col, "Timestamp"]).sum())
    if key_dups > 0:
        cleaned = cleaned.drop_duplicates(subset=[entity_col, "Timestamp"], keep="first").reset_index(drop=True)

    present_pollutants = [c for c in POLLUTANT_COLS if c in cleaned.columns]
    if remove_negative:
        for col in present_pollutants + ([TARGET_COL] if TARGET_COL in cleaned.columns else []):
            cleaned.loc[cleaned[col] < 0, col] = np.nan

    # Drop pollutants exceeding missingness threshold (e.g. Xylene 61-80% missing)
    dropped_cols: list[str] = []
    for col in present_pollutants:
        miss_rate = float(cleaned[col].isna().mean())
        if miss_rate > missing_col_threshold:
            dropped_cols.append(col)
    if dropped_cols:
        cleaned = cleaned.drop(columns=dropped_cols)
        present_pollutants = [c for c in present_pollutants if c not in dropped_cols]

    # Bounded forward-only interpolation within each entity (prevents future peeking)
    if interpolate_within_entity and present_pollutants:
        cleaned[present_pollutants] = (
            cleaned.groupby(entity_col, sort=False)[present_pollutants]
            .ffill(limit=max_interp_gap)
        )

    rows_before_target_drop = len(cleaned)
    if drop_missing_target and TARGET_COL in cleaned.columns:
        cleaned = cleaned.dropna(subset=[TARGET_COL]).reset_index(drop=True)

    report = {
        "initial_rows": int(len(df)),
        "exact_duplicates_removed": exact_dups,
        "key_duplicates_removed": key_dups,
        "dropped_high_missing_cols": dropped_cols,
        "rows_dropped_missing_target": int(rows_before_target_drop - len(cleaned)),
        "final_rows": int(len(cleaned)),
    }
    return cleaned, report


def chronological_split(
    df: pd.DataFrame,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    time_col: str = "Timestamp",
    val_start: Optional[str] = None,
    test_start: Optional[str] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a time-series DataFrame chronologically into train, validation, and test.

    If `val_start` and `test_start` are provided, splits by calendar date across
    all entities; otherwise splits globally by timestamp quantiles so no future
    timestamps appear in training.
    """
    if val_ratio + test_ratio >= 0.8:
        raise ValueError("val_ratio + test_ratio must leave sufficient training data.")

    ordered = df.sort_values(time_col).reset_index(drop=True)

    if val_start is not None and test_start is not None:
        v_dt = pd.to_datetime(val_start)
        t_dt = pd.to_datetime(test_start)
        train_df = ordered[ordered[time_col] < v_dt].copy()
        val_df = ordered[(ordered[time_col] >= v_dt) & (ordered[time_col] < t_dt)].copy()
        test_df = ordered[ordered[time_col] >= t_dt].copy()
        return train_df, val_df, test_df

    unique_ts = np.sort(ordered[time_col].unique())
    n_ts = len(unique_ts)
    train_end_idx = int(n_ts * (1.0 - val_ratio - test_ratio))
    val_end_idx = int(n_ts * (1.0 - test_ratio))

    val_cutoff = unique_ts[max(1, train_end_idx)]
    test_cutoff = unique_ts[max(2, val_end_idx)]

    train_df = ordered[ordered[time_col] < val_cutoff].copy()
    val_df = ordered[(ordered[time_col] >= val_cutoff) & (ordered[time_col] < test_cutoff)].copy()
    test_df = ordered[ordered[time_col] >= test_cutoff].copy()
    return train_df, val_df, test_df


@dataclass
class AirQualityPreprocessor:
    """Fit-on-train preprocessor for outlier clipping, imputation, encoding, and scaling."""

    scaler_type: str = "robust"  # "robust" | "standard" | "none"
    clip_quantiles: Optional[tuple[float, float]] = (0.001, 0.995)
    numeric_cols: list[str] = field(default_factory=list)
    categorical_cols: list[str] = field(default_factory=list)

    _lower_bounds: dict[str, float] = field(default_factory=dict, init=False)
    _upper_bounds: dict[str, float] = field(default_factory=dict, init=False)
    _imputer: Optional[SimpleImputer] = field(default=None, init=False)
    _scaler: Optional[object] = field(default=None, init=False)
    _encoder: Optional[OrdinalEncoder] = field(default=None, init=False)
    feature_names_out_: list[str] = field(default_factory=list, init=False)

    def fit(self, X: pd.DataFrame) -> "AirQualityPreprocessor":
        """Learn clipping quantiles, medians, encoding categories, and scaling from X_train."""
        if not self.numeric_cols:
            self.numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        if not self.categorical_cols:
            self.categorical_cols = X.select_dtypes(exclude=[np.number, "datetime64[ns]"]).columns.tolist()

        X_num = X[self.numeric_cols].copy()
        if self.clip_quantiles is not None and self.numeric_cols:
            q_low, q_high = self.clip_quantiles
            for col in self.numeric_cols:
                series = X_num[col].dropna()
                if not series.empty:
                    self._lower_bounds[col] = float(series.quantile(q_low))
                    self._upper_bounds[col] = float(series.quantile(q_high))
                    X_num[col] = X_num[col].clip(self._lower_bounds[col], self._upper_bounds[col])

        if self.numeric_cols:
            self._imputer = SimpleImputer(strategy="median")
            X_num_imp = self._imputer.fit_transform(X_num)

            if self.scaler_type == "robust":
                self._scaler = RobustScaler()
                self._scaler.fit(X_num_imp)
            elif self.scaler_type == "standard":
                self._scaler = StandardScaler()
                self._scaler.fit(X_num_imp)
            else:
                self._scaler = None

        if self.categorical_cols:
            self._encoder = OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            )
            self._encoder.fit(X[self.categorical_cols].astype(str))

        self.feature_names_out_ = list(self.numeric_cols) + list(self.categorical_cols)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply fitted outlier clipping, imputation, scaling, and encoding."""
        parts: list[pd.DataFrame] = []

        if self.numeric_cols:
            X_num = X[self.numeric_cols].copy()
            if self.clip_quantiles is not None:
                for col in self.numeric_cols:
                    if col in self._lower_bounds:
                        X_num[col] = X_num[col].clip(
                            self._lower_bounds[col], self._upper_bounds[col]
                        )
            arr_num = self._imputer.transform(X_num)
            if self._scaler is not None:
                arr_num = self._scaler.transform(arr_num)
            parts.append(pd.DataFrame(arr_num, columns=self.numeric_cols, index=X.index))

        if self.categorical_cols and self._encoder is not None:
            arr_cat = self._encoder.transform(X[self.categorical_cols].astype(str))
            parts.append(pd.DataFrame(arr_cat, columns=self.categorical_cols, index=X.index))

        if not parts:
            return pd.DataFrame(index=X.index)
        return pd.concat(parts, axis=1)

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.fit(X).transform(X)
