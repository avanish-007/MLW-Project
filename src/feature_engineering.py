"""Domain-driven temporal, lag, rolling, and interaction feature engineering."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression

if __package__ in (None, ""):
    _PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)

from src.data_loader import TARGET_COL, get_entity_col


def _map_india_season(month: pd.Series) -> pd.Series:
    """Map calendar month (1-12) to Indian meteorological season codes (0-3)."""
    # 0: Winter (Dec-Feb), 1: Summer/Pre-Monsoon (Mar-May),
    # 2: Monsoon (Jun-Sep), 3: Post-Monsoon (Oct-Nov)
    return month.map(
        {
            12: 0, 1: 0, 2: 0,
            3: 1, 4: 1, 5: 1,
            6: 2, 7: 2, 8: 2, 9: 2,
            10: 3, 11: 3,
        }
    ).astype(int)


def add_temporal_features(df: pd.DataFrame, include_hourly: bool = False) -> pd.DataFrame:
    """Extract calendar, seasonal, and cyclical trigonometric time features."""
    out = df.copy()
    ts = pd.to_datetime(out["Timestamp"])

    out["year"] = ts.dt.year
    out["month"] = ts.dt.month
    out["day"] = ts.dt.day
    out["dayofweek"] = ts.dt.dayofweek
    out["dayofyear"] = ts.dt.dayofyear
    out["is_weekend"] = (out["dayofweek"] >= 5).astype(int)
    out["season"] = _map_india_season(out["month"])

    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12.0)
    out["dow_sin"] = np.sin(2 * np.pi * out["dayofweek"] / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * out["dayofweek"] / 7.0)

    if include_hourly:
        out["hour"] = ts.dt.hour
        out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24.0)
        out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24.0)

    return out


def add_pollutant_interactions(df: pd.DataFrame) -> pd.DataFrame:
    """Create atmospheric chemistry ratios and composite particulate/gas loads."""
    out = df.copy()
    eps = 1e-3

    if "PM2.5" in out.columns and "PM10" in out.columns:
        out["PM25_to_PM10_ratio"] = out["PM2.5"] / (out["PM10"] + eps)
        out["Particulate_Total"] = out["PM2.5"] + out["PM10"]

    if "NO" in out.columns and "NO2" in out.columns:
        out["NO_to_NO2_ratio"] = out["NO"] / (out["NO2"] + eps)

    gas_cols = [c for c in ["NO2", "SO2", "O3"] if c in out.columns]
    if len(gas_cols) >= 2:
        out["Gas_Total"] = out[gas_cols].sum(axis=1, min_count=1)

    return out


def add_lag_and_rolling_features(
    df: pd.DataFrame,
    entity_col: Optional[str] = None,
    target_lags: tuple[int, ...] = (1, 2, 3, 7),
    pollutant_lags: tuple[int, ...] = (1, 3),
    rolling_windows: tuple[int, ...] = (3, 7, 14),
    lag_pollutants: tuple[str, ...] = ("PM2.5", "PM10", "NO2", "CO", "SO2", "O3"),
) -> pd.DataFrame:
    """Generate autoregressive lags and causal rolling statistics per entity.

    Every feature at row t uses observations strictly at <= t so that predicting
    target at t + horizon contains zero future leakage.
    """
    out = df.copy()
    if entity_col is None:
        entity_col = get_entity_col(out)

    out = out.sort_values([entity_col, "Timestamp"]).reset_index(drop=True)
    grp = out.groupby(entity_col, sort=False)

    if TARGET_COL in out.columns:
        for lag in target_lags:
            out[f"{TARGET_COL}_lag_{lag}"] = grp[TARGET_COL].shift(lag)

        out[f"{TARGET_COL}_diff_1"] = out[TARGET_COL] - grp[TARGET_COL].shift(1)

        for w in rolling_windows:
            rolled = grp[TARGET_COL].transform(
                lambda s: s.rolling(window=w, min_periods=1).mean()
            )
            rolled_std = grp[TARGET_COL].transform(
                lambda s: s.rolling(window=w, min_periods=2).std()
            ).fillna(0.0)
            out[f"{TARGET_COL}_roll_mean_{w}"] = rolled
            out[f"{TARGET_COL}_roll_std_{w}"] = rolled_std

    for col in lag_pollutants:
        if col in out.columns:
            for lag in pollutant_lags:
                out[f"{col}_lag_{lag}"] = grp[col].shift(lag)

    return out


def build_forecasting_dataset(
    df: pd.DataFrame,
    horizon: int = 1,
    granularity: str = "daily",
    entity_col: Optional[str] = None,
    target_lags: Optional[tuple[int, ...]] = None,
    rolling_windows: Optional[tuple[int, ...]] = None,
    include_current_pollutants: bool = True,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Construct supervised (X, y, meta) for forecasting AQI(t + horizon).

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned air quality DataFrame containing `Timestamp` and `AQI`.
    horizon : int
        Number of steps ahead to forecast (1 = next day or next hour).
    granularity : str
        'daily' or 'hourly'; chooses sensible default lags/windows.
    include_current_pollutants : bool
        If True, pollutant readings observed at time t are included as predictors
        for AQI at t + horizon (valid forecasting since t < t + horizon).
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1 for forecasting.")

    if entity_col is None:
        entity_col = get_entity_col(df)

    include_hourly = granularity == "hourly"
    if target_lags is None:
        target_lags = (1, 2, 3, 6, 12, 24) if include_hourly else (1, 2, 3, 7, 14)
    if rolling_windows is None:
        rolling_windows = (6, 24, 72) if include_hourly else (3, 7, 14)

    feat_df = add_temporal_features(df, include_hourly=include_hourly)
    feat_df = add_pollutant_interactions(feat_df)
    feat_df = add_lag_and_rolling_features(
        feat_df,
        entity_col=entity_col,
        target_lags=target_lags,
        pollutant_lags=(1, 2) if not include_hourly else (1, 6, 24),
        rolling_windows=rolling_windows,
    )

    # Current AQI at time t is known when forecasting t + horizon
    feat_df["AQI_current"] = feat_df[TARGET_COL]

    # Match the exact future calendar timestamp. A row shift silently changes a
    # "next day" task into "next available observation" when dates are missing.
    step = pd.Timedelta(hours=horizon) if include_hourly else pd.Timedelta(days=horizon)
    target_lookup = feat_df[[entity_col, "Timestamp", TARGET_COL]].copy()
    target_lookup["Timestamp"] = pd.to_datetime(target_lookup["Timestamp"])
    target_lookup = target_lookup.rename(
        columns={"Timestamp": "target_timestamp", TARGET_COL: "target_future_aqi"}
    )
    feat_df["target_timestamp"] = pd.to_datetime(feat_df["Timestamp"]) + step
    feat_df = feat_df.merge(
        target_lookup,
        on=[entity_col, "target_timestamp"],
        how="left",
        validate="many_to_one",
    )

    # Drop rows without future target or without lag_1 history
    lag1_col = f"{TARGET_COL}_lag_1"
    valid_mask = feat_df["target_future_aqi"].notna() & feat_df[lag1_col].notna()
    feat_df = feat_df[valid_mask].reset_index(drop=True)

    exclude_cols = {
        "Date",
        "Datetime",
        "Timestamp",
        "target_timestamp",
        "target_future_aqi",
        TARGET_COL,
        "AQI_Bucket",
        "StationName",
        "State",
        "Status",
    }
    if not include_current_pollutants:
        current_pols = {
            "PM2.5", "PM10", "NO", "NO2", "NOx", "NH3",
            "CO", "SO2", "O3", "Benzene", "Toluene", "Xylene",
        }
        exclude_cols |= current_pols

    if entity_col == "StationId" and "City" in feat_df.columns:
        # Keep both StationId and City as categorical context if present
        pass

    feature_cols = [c for c in feat_df.columns if c not in exclude_cols]
    X = feat_df[feature_cols].copy()
    y = feat_df["target_future_aqi"].astype(float).copy()
    meta_cols = [c for c in [entity_col, "City", "StationId", "Timestamp", "target_timestamp"] if c in feat_df.columns]
    meta = feat_df[list(dict.fromkeys(meta_cols))].copy()
    return X, y, meta


def select_features(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    method: str = "mutual_info",
    top_k: int = 20,
    random_state: int = 42,
) -> tuple[list[str], pd.DataFrame]:
    """Rank and select top_k features strictly on training data.

    Returns (selected_feature_names, ranking_dataframe).
    """
    num_df = X_train.select_dtypes(include=[np.number]).copy()
    num_df = num_df.fillna(num_df.median(numeric_only=True))
    non_num_cols = [c for c in X_train.columns if c not in num_df.columns]

    if method == "correlation":
        scores = num_df.apply(lambda col: abs(col.corr(y_train))).fillna(0.0)
    elif method == "mutual_info":
        sample_n = min(len(num_df), 20000)
        if len(num_df) > sample_n:
            idx = np.random.default_rng(random_state).choice(len(num_df), size=sample_n, replace=False)
            X_s, y_s = num_df.iloc[idx], y_train.iloc[idx]
        else:
            X_s, y_s = num_df, y_train
        mi = mutual_info_regression(X_s, y_s, random_state=random_state)
        scores = pd.Series(mi, index=num_df.columns)
    else:
        raise ValueError(f"Unsupported selection method: {method}")

    ranking = (
        pd.DataFrame({"feature": scores.index, "score": scores.values})
        .sort_values("score", ascending=False)
        .reset_index(drop=True)
    )
    selected_num = ranking["feature"].head(top_k).tolist()
    selected = selected_num + non_num_cols
    return selected, ranking
