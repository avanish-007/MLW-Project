"""What-if emission intervention simulator using CPCB sub-indices & forecasting."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    _PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)

from src.data_loader import TARGET_COL
from src.forecasting import forecast_entity_aqi, load_model_bundle
from src.preprocessing import assign_aqi_bucket

# Official Indian National AQI (CPCB) breakpoints:
# (C_low, C_high, I_low, I_high)
# Note: CO is in mg/m3; PM2.5, PM10, NO2, NH3, SO2, O3 are in ug/m3.
CPCB_BREAKPOINTS: dict[str, list[tuple[float, float, int, int]]] = {
    "PM2.5": [
        (0, 30, 0, 50),
        (30, 60, 51, 100),
        (60, 90, 101, 200),
        (90, 120, 201, 300),
        (120, 250, 301, 400),
        (250, 1000, 401, 500),
    ],
    "PM10": [
        (0, 50, 0, 50),
        (50, 100, 51, 100),
        (100, 250, 101, 200),
        (250, 350, 201, 300),
        (350, 430, 301, 400),
        (430, 1500, 401, 500),
    ],
    "NO2": [
        (0, 40, 0, 50),
        (40, 80, 51, 100),
        (80, 180, 101, 200),
        (180, 280, 201, 300),
        (280, 400, 301, 400),
        (400, 1000, 401, 500),
    ],
    "NH3": [
        (0, 200, 0, 50),
        (200, 400, 51, 100),
        (400, 800, 101, 200),
        (800, 1200, 201, 300),
        (1200, 1800, 301, 400),
        (1800, 3000, 401, 500),
    ],
    "CO": [
        (0.0, 1.0, 0, 50),
        (1.0, 2.0, 51, 100),
        (2.0, 10.0, 101, 200),
        (10.0, 17.0, 201, 300),
        (17.0, 34.0, 301, 400),
        (34.0, 200.0, 401, 500),
    ],
    "SO2": [
        (0, 40, 0, 50),
        (40, 80, 51, 100),
        (80, 380, 101, 200),
        (380, 800, 201, 300),
        (800, 1600, 301, 400),
        (1600, 3000, 401, 500),
    ],
    "O3": [
        (0, 50, 0, 50),
        (50, 100, 51, 100),
        (100, 168, 101, 200),
        (168, 208, 201, 300),
        (208, 748, 301, 400),
        (748, 1500, 401, 500),
    ],
}


def compute_subindex(pollutant: str, concentration: float) -> Optional[float]:
    """Compute the CPCB sub-index for a single pollutant concentration."""
    if pollutant not in CPCB_BREAKPOINTS or concentration is None or np.isnan(concentration):
        return None
    val = max(0.0, float(concentration))
    bps = CPCB_BREAKPOINTS[pollutant]
    for c_lo, c_hi, i_lo, i_hi in bps:
        if val <= c_hi:
            return i_lo + ((i_hi - i_lo) / (c_hi - c_lo)) * (val - c_lo)
    # Linear extrapolation above the highest breakpoint
    c_lo, c_hi, i_lo, i_hi = bps[-1]
    return i_lo + ((i_hi - i_lo) / (c_hi - c_lo)) * (val - c_lo)


def compute_cpcb_aqi(pollutants: dict[str, float]) -> dict[str, Any]:
    """Calculate overall CPCB AQI, bucket, and dominant pollutant from concentrations."""
    sub_indices: dict[str, float] = {}
    for pol, val in pollutants.items():
        si = compute_subindex(pol, val)
        if si is not None:
            sub_indices[pol] = round(float(si), 2)

    if not sub_indices:
        return {
            "aqi": None,
            "aqi_bucket": "Unknown",
            "dominant_pollutant": None,
            "sub_indices": {},
        }

    dominant = max(sub_indices, key=lambda k: sub_indices[k])
    overall = round(sub_indices[dominant], 2)
    bucket = str(assign_aqi_bucket([overall]).iloc[0])
    return {
        "aqi": overall,
        "aqi_bucket": bucket,
        "dominant_pollutant": dominant,
        "sub_indices": sub_indices,
    }


def simulate_pollutant_intervention(
    history_df: pd.DataFrame,
    entity: str,
    adjustments_pct: dict[str, float],
    steps: int = 7,
    model_bundle: Optional[dict[str, Any]] = None,
    models_dir: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Simulate policy/emission percentage changes on immediate CPCB AQI and forecast.

    Parameters
    ----------
    adjustments_pct : dict[str, float]
        Mapping from pollutant name to percentage change, e.g. {"PM2.5": -30.0, "NO2": -20.0}.
    """
    bundle = model_bundle if model_bundle is not None else load_model_bundle(models_dir)
    entity_col = bundle["entity_col"]

    ent_df = history_df[history_df[entity_col] == entity].sort_values("Timestamp").copy()
    if ent_df.empty:
        raise ValueError(f"No observations found for {entity_col}='{entity}'.")

    latest = ent_df.iloc[-1]
    base_pols = {
        pol: float(latest[pol])
        for pol in CPCB_BREAKPOINTS
        if pol in ent_df.columns and pd.notna(latest[pol])
    }
    sim_pols = {}
    for pol, val in base_pols.items():
        pct = float(adjustments_pct.get(pol, 0.0))
        sim_pols[pol] = max(0.0, val * (1.0 + pct / 100.0))

    base_cpcb = compute_cpcb_aqi(base_pols)
    sim_cpcb = compute_cpcb_aqi(sim_pols)

    # Apply the same proportional adjustments to recent window before forecasting
    sim_df = ent_df.copy()
    for pol, pct in adjustments_pct.items():
        if pol in sim_df.columns:
            sim_df[pol] = (sim_df[pol] * (1.0 + float(pct) / 100.0)).clip(lower=0.0)

    if sim_cpcb["aqi"] is not None:
        # Update latest AQI anchor consistently with simulated emissions
        sim_df.loc[sim_df.index[-1], TARGET_COL] = sim_cpcb["aqi"]

    baseline_forecast = forecast_entity_aqi(ent_df, entity=entity, steps=steps, model_bundle=bundle)
    simulated_forecast = forecast_entity_aqi(sim_df, entity=entity, steps=steps, model_bundle=bundle)

    comparison = baseline_forecast[["Step", "Timestamp", "Forecast_AQI", "Predicted_Bucket"]].rename(
        columns={"Forecast_AQI": "Baseline_Forecast_AQI", "Predicted_Bucket": "Baseline_Bucket"}
    )
    comparison["Simulated_Forecast_AQI"] = simulated_forecast["Forecast_AQI"].values
    comparison["Simulated_Bucket"] = simulated_forecast["Predicted_Bucket"].values
    comparison["Delta_AQI"] = (
        comparison["Simulated_Forecast_AQI"] - comparison["Baseline_Forecast_AQI"]
    ).round(2)

    return {
        "entity": entity,
        "adjustments_pct": adjustments_pct,
        "baseline_cpcb": base_cpcb,
        "simulated_cpcb": sim_cpcb,
        "immediate_delta_aqi": (
            round(sim_cpcb["aqi"] - base_cpcb["aqi"], 2)
            if (sim_cpcb["aqi"] is not None and base_cpcb["aqi"] is not None)
            else None
        ),
        "forecast_comparison": comparison,
    }
