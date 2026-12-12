"""Multi-step recursive AQI forecasting using serialized AeroSense-AI models."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd

if __package__ in (None, ""):
    _PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)

from src.data_loader import POLLUTANT_COLS, TARGET_COL
from src.feature_engineering import _map_india_season, add_pollutant_interactions
from src.preprocessing import assign_aqi_bucket

DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MAX_FORECAST_YEARS = 3


def load_model_bundle(models_dir: Optional[str | Path] = None) -> dict[str, Any]:
    """Load `best_model.pkl` containing the fitted model and preprocessor."""
    base = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
    path = base / "best_model.pkl"
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {path}. Run `python -m src.train_model` first."
        )
    return joblib.load(path)


def load_model_metadata(models_dir: Optional[str | Path] = None) -> dict[str, Any]:
    """Load `model_metadata.json` for dashboard metrics and model info."""
    base = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
    path = base / "model_metadata.json"
    if not path.exists():
        raise FileNotFoundError(f"Model metadata not found at {path}.")
    return json.loads(path.read_text(encoding="utf-8"))


def _build_single_step_features(
    history_df: pd.DataFrame,
    current_ts: pd.Timestamp,
    entity_col: str,
    entity_val: str,
    feature_names: list[str],
    granularity: str,
) -> pd.DataFrame:
    """Construct one feature row matching `feature_names` from entity history <= current_ts."""
    hist = history_df.sort_values("Timestamp").reset_index(drop=True)
    latest = hist.iloc[-1]
    row: dict[str, Any] = {}

    row[entity_col] = entity_val
    if "City" in feature_names and "City" not in row:
        row["City"] = latest["City"] if "City" in hist.columns else entity_val
    if "StationId" in feature_names and "StationId" not in row:
        row["StationId"] = latest["StationId"] if "StationId" in hist.columns else entity_val

    # Calendar features at current anchor timestamp t
    row["year"] = current_ts.year
    row["month"] = current_ts.month
    row["day"] = current_ts.day
    row["dayofweek"] = current_ts.dayofweek
    row["dayofyear"] = current_ts.dayofyear
    row["is_weekend"] = int(current_ts.dayofweek >= 5)
    row["season"] = int(_map_india_season(pd.Series([current_ts.month])).iloc[0])
    row["month_sin"] = float(np.sin(2 * np.pi * current_ts.month / 12.0))
    row["month_cos"] = float(np.cos(2 * np.pi * current_ts.month / 12.0))
    row["dow_sin"] = float(np.sin(2 * np.pi * current_ts.dayofweek / 7.0))
    row["dow_cos"] = float(np.cos(2 * np.pi * current_ts.dayofweek / 7.0))

    if granularity == "hourly":
        row["hour"] = current_ts.hour
        row["hour_sin"] = float(np.sin(2 * np.pi * current_ts.hour / 24.0))
        row["hour_cos"] = float(np.cos(2 * np.pi * current_ts.hour / 24.0))

    # Current pollutant levels & interactions
    for col in POLLUTANT_COLS:
        if col in hist.columns:
            row[col] = latest[col]

    inter_df = add_pollutant_interactions(pd.DataFrame([row]))
    for col in inter_df.columns:
        row[col] = inter_df.iloc[0][col]

    aqi_series = hist[TARGET_COL].astype(float)
    row["AQI_current"] = float(aqi_series.iloc[-1])

    # Target lags & diff & rolling stats
    n = len(aqi_series)
    row[f"{TARGET_COL}_diff_1"] = (
        float(aqi_series.iloc[-1] - aqi_series.iloc[-2]) if n >= 2 else 0.0
    )

    for feat in feature_names:
        if feat.startswith(f"{TARGET_COL}_lag_"):
            lag = int(feat.split("_")[-1])
            row[feat] = float(aqi_series.iloc[-1 - lag]) if n > lag else float(aqi_series.iloc[0])
        elif feat.startswith(f"{TARGET_COL}_roll_mean_"):
            w = int(feat.split("_")[-1])
            row[feat] = float(aqi_series.tail(w).mean())
        elif feat.startswith(f"{TARGET_COL}_roll_std_"):
            w = int(feat.split("_")[-1])
            tail = aqi_series.tail(w)
            row[feat] = float(tail.std()) if len(tail) >= 2 else 0.0
        elif "_lag_" in feat:
            pol, _, lag_str = feat.partition("_lag_")
            lag = int(lag_str)
            if pol in hist.columns:
                row[feat] = hist[pol].iloc[-1 - lag] if n > lag else hist[pol].iloc[0]

    ordered = {col: row.get(col, np.nan) for col in feature_names}
    return pd.DataFrame([ordered])


def forecast_entity_aqi(
    df: pd.DataFrame,
    entity: str,
    steps: int = 7,
    model_bundle: Optional[dict[str, Any]] = None,
    models_dir: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Generate recursive multi-step AQI forecasts with 90% uncertainty bounds."""
    if steps < 1:
        raise ValueError("steps must be >= 1.")

    bundle = model_bundle if model_bundle is not None else load_model_bundle(models_dir)
    model = bundle["model"]
    preprocessor = bundle["preprocessor"]
    feature_names: list[str] = bundle["feature_names"]
    granularity: str = bundle["granularity"]
    entity_col: str = bundle["entity_col"]
    res_stats: dict[str, float] = bundle.get("residual_stats", {})

    entity_df = df[df[entity_col] == entity].copy()
    if entity_df.empty:
        raise ValueError(f"No rows found for {entity_col}='{entity}'.")

    entity_df = entity_df.sort_values("Timestamp").reset_index(drop=True)
    history = entity_df.tail(90).copy()

    step_delta = pd.Timedelta(hours=1) if granularity == "hourly" else pd.Timedelta(days=1)
    p05 = float(res_stats.get("p05_residual", -35.0))
    p95 = float(res_stats.get("p95_residual", 35.0))

    forecasts: list[dict[str, Any]] = []
    for step_idx in range(1, steps + 1):
        anchor_ts = pd.to_datetime(history["Timestamp"].iloc[-1])
        target_ts = anchor_ts + step_delta

        X_step = _build_single_step_features(
            history_df=history,
            current_ts=anchor_ts,
            entity_col=entity_col,
            entity_val=entity,
            feature_names=feature_names,
            granularity=granularity,
        )
        X_proc = preprocessor.transform(X_step)
        pred_aqi = float(np.clip(model.predict(X_proc)[0], 0.0, 2000.0))

        # Uncertainty grows smoothly with sqrt(horizon)
        scale = np.sqrt(step_idx)
        lower_aqi = max(0.0, pred_aqi + p05 * scale)
        upper_aqi = max(lower_aqi, pred_aqi + p95 * scale)

        forecasts.append(
            {
                entity_col: entity,
                "Step": step_idx,
                "Timestamp": target_ts,
                "Forecast_AQI": round(pred_aqi, 2),
                "Lower_90": round(lower_aqi, 2),
                "Upper_90": round(upper_aqi, 2),
                "Predicted_Bucket": str(assign_aqi_bucket([pred_aqi]).iloc[0]),
            }
        )

        # Append predicted AQI to rolling history (carry forward last known pollutants)
        next_row = history.iloc[-1].copy()
        next_row["Timestamp"] = target_ts
        next_row[TARGET_COL] = pred_aqi
        history = pd.concat([history, pd.DataFrame([next_row])], ignore_index=True)

    return pd.DataFrame(forecasts)


def forecast_entity_aqi_for_date(
    df: pd.DataFrame,
    entity: str,
    target_date: str | pd.Timestamp,
    model_bundle: Optional[dict[str, Any]] = None,
    models_dir: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Forecast daily AQI on a requested date, at most three years after history."""
    bundle = model_bundle if model_bundle is not None else load_model_bundle(models_dir)
    if bundle.get("granularity") != "daily":
        raise ValueError("Date-based forecasts require a daily AQI model.")

    entity_col = bundle["entity_col"]
    if entity_col not in df.columns:
        raise ValueError(f"Input data must contain the model entity column '{entity_col}'.")
    entity_df = df[df[entity_col].astype(str) == str(entity)]
    if entity_df.empty:
        raise ValueError(f"No rows found for {entity_col}='{entity}'.")

    latest_date = pd.to_datetime(entity_df["Timestamp"], errors="coerce").max()
    if pd.isna(latest_date):
        raise ValueError(f"No valid observation dates found for {entity_col}='{entity}'.")

    requested_date = pd.Timestamp(target_date).normalize()
    latest_day = pd.Timestamp(latest_date).normalize()
    max_date = latest_day + pd.DateOffset(years=MAX_FORECAST_YEARS)
    if requested_date <= latest_day:
        raise ValueError("Choose a date after the latest available observation.")
    if requested_date > max_date:
        raise ValueError(
            f"Forecast dates are limited to {MAX_FORECAST_YEARS} years after the latest observation ({max_date:%d %b %Y})."
        )

    steps = (requested_date - latest_day).days
    forecasts = forecast_entity_aqi(
        df=df,
        entity=entity,
        steps=steps,
        model_bundle=bundle,
    )
    matching = forecasts[
        pd.to_datetime(forecasts["Timestamp"]).dt.normalize() == requested_date
    ]
    if matching.empty:
        raise RuntimeError("The model did not produce a forecast for the requested date.")
    return matching.tail(1).reset_index(drop=True)


def forecast_all_entities(
    df: pd.DataFrame,
    steps: int = 7,
    entities: Optional[list[str]] = None,
    model_bundle: Optional[dict[str, Any]] = None,
    models_dir: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Run multi-step forecasts across multiple cities or stations."""
    bundle = model_bundle if model_bundle is not None else load_model_bundle(models_dir)
    entity_col = bundle["entity_col"]
    target_entities = entities if entities is not None else sorted(df[entity_col].dropna().unique().tolist())

    frames = []
    for ent in target_entities:
        sub = df[df[entity_col] == ent]
        if len(sub.dropna(subset=[TARGET_COL])) < 2:
            continue
        frames.append(
            forecast_entity_aqi(
                df=sub,
                entity=ent,
                steps=steps,
                model_bundle=bundle,
            )
        )
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)
