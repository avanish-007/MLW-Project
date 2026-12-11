"""Pollution hotspot ranking, spike detection, and station/city clustering."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

if __package__ in (None, ""):
    _PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)

from src.data_loader import POLLUTANT_COLS, TARGET_COL, get_entity_col

# Approximate coordinates (lat, lon) for all 26 cities in city_day / city_hour
# because stations.csv does not include geographic coordinates.
CITY_COORDINATES: dict[str, tuple[float, float]] = {
    "Ahmedabad": (23.0225, 72.5714),
    "Aizawl": (23.7271, 92.7176),
    "Amaravati": (16.5062, 80.6480),
    "Amritsar": (31.6340, 74.8723),
    "Bengaluru": (12.9716, 77.5946),
    "Bhopal": (23.2599, 77.4126),
    "Brajrajnagar": (21.8256, 83.9182),
    "Chandigarh": (30.7333, 76.7794),
    "Chennai": (13.0827, 80.2707),
    "Coimbatore": (11.0168, 76.9558),
    "Delhi": (28.7041, 77.1025),
    "Ernakulam": (9.9816, 76.2999),
    "Gurugram": (28.4595, 77.0266),
    "Guwahati": (26.1445, 91.7362),
    "Hyderabad": (17.3850, 78.4867),
    "Jaipur": (26.9124, 75.7873),
    "Jorapokhar": (23.7000, 86.4128),
    "Kochi": (9.9312, 76.2673),
    "Kolkata": (22.5726, 88.3639),
    "Lucknow": (26.8467, 80.9462),
    "Mumbai": (19.0760, 72.8777),
    "Patna": (25.5941, 85.1376),
    "Shillong": (25.5788, 91.8933),
    "Talcher": (20.9500, 85.2167),
    "Thiruvananthapuram": (8.5241, 76.9366),
    "Visakhapatnam": (17.6868, 83.2185),
}


def enrich_with_city_coordinates(df: pd.DataFrame) -> pd.DataFrame:
    """Attach `Latitude` and `Longitude` columns using `CITY_COORDINATES`."""
    out = df.copy()
    if "City" in out.columns:
        out["Latitude"] = out["City"].map(lambda c: CITY_COORDINATES.get(c, (np.nan, np.nan))[0])
        out["Longitude"] = out["City"].map(lambda c: CITY_COORDINATES.get(c, (np.nan, np.nan))[1])
    return out


def detect_hotspots(
    df: pd.DataFrame,
    group_col: Optional[str] = None,
    severe_threshold: float = 200.0,
    min_observations: int = 30,
    top_n: Optional[int] = None,
) -> pd.DataFrame:
    """Rank cities or monitoring stations by composite pollution severity."""
    if group_col is None:
        group_col = get_entity_col(df)

    valid = df.dropna(subset=[TARGET_COL]).copy()
    if valid.empty:
        return pd.DataFrame()

    rows: list[dict] = []
    for entity, grp in valid.groupby(group_col):
        if len(grp) < min_observations:
            continue
        aqi = grp[TARGET_COL].astype(float)
        unhealthy_pct = float((aqi > severe_threshold).mean() * 100.0)
        severe_pct = float((aqi > 400.0).mean() * 100.0)
        mean_aqi = float(aqi.mean())
        p95_aqi = float(aqi.quantile(0.95))

        rec: dict = {
            group_col: entity,
            "Observations": int(len(grp)),
            "Mean_AQI": round(mean_aqi, 2),
            "Median_AQI": round(float(aqi.median()), 2),
            "P95_AQI": round(p95_aqi, 2),
            "Max_AQI": round(float(aqi.max()), 2),
            "Unhealthy_Pct": round(unhealthy_pct, 2),
            "Severe_Pct": round(severe_pct, 2),
        }
        if "PM2.5" in grp.columns:
            rec["Mean_PM2.5"] = round(float(grp["PM2.5"].mean()), 2)
        if "PM10" in grp.columns:
            rec["Mean_PM10"] = round(float(grp["PM10"].mean()), 2)
        if group_col == "StationId":
            for meta_col in ["StationName", "City", "State", "Status"]:
                if meta_col in grp.columns:
                    rec[meta_col] = grp[meta_col].dropna().iloc[0] if not grp[meta_col].dropna().empty else "Unknown"
        rows.append(rec)

    res = pd.DataFrame(rows)
    if res.empty:
        return res

    # Composite Hotspot_Score (0-100) combining mean AQI, P95 AQI, and Unhealthy %
    def _minmax(s: pd.Series) -> pd.Series:
        rng = float(s.max() - s.min())
        return (s - s.min()) / rng if rng > 1e-9 else pd.Series(0.5, index=s.index)

    score = (
        0.40 * _minmax(res["Mean_AQI"])
        + 0.35 * _minmax(res["P95_AQI"])
        + 0.25 * _minmax(res["Unhealthy_Pct"])
    ) * 100.0
    res["Hotspot_Score"] = score.round(2)
    res["Severity_Tier"] = pd.cut(
        res["Hotspot_Score"],
        bins=[-0.1, 33.3, 66.6, 100.1],
        labels=["Low", "Moderate", "High"],
    ).astype(str)

    res = enrich_with_city_coordinates(res)
    res = res.sort_values("Hotspot_Score", ascending=False).reset_index(drop=True)
    if top_n is not None:
        return res.head(top_n).copy()
    return res


def detect_pollution_spikes(
    df: pd.DataFrame,
    entity: str,
    entity_col: Optional[str] = None,
    window: int = 14,
    z_threshold: float = 2.5,
) -> pd.DataFrame:
    """Identify abnormal temporal AQI spikes within a city or station."""
    if entity_col is None:
        entity_col = get_entity_col(df)

    sub = df[df[entity_col] == entity].dropna(subset=[TARGET_COL]).copy()
    sub = sub.sort_values("Timestamp").reset_index(drop=True)
    if sub.empty:
        return sub

    rolling_mean = sub[TARGET_COL].rolling(window=window, min_periods=3).mean()
    rolling_std = sub[TARGET_COL].rolling(window=window, min_periods=3).std().replace(0.0, np.nan)
    sub["Rolling_Mean"] = rolling_mean.round(2)
    sub["Spike_ZScore"] = ((sub[TARGET_COL] - rolling_mean) / rolling_std).round(2)
    sub["Is_Spike"] = sub["Spike_ZScore"] >= z_threshold
    return sub[sub["Is_Spike"]].reset_index(drop=True)


def cluster_pollution_profiles(
    df: pd.DataFrame,
    group_col: Optional[str] = None,
    n_clusters: int = 4,
    random_state: int = 42,
) -> pd.DataFrame:
    """Group cities or stations into pollution regimes using K-Means clustering."""
    if group_col is None:
        group_col = get_entity_col(df)

    candidate_cols = [c for c in ["PM2.5", "PM10", "NO2", "CO", "SO2", "O3", TARGET_COL] if c in df.columns]
    agg = df.groupby(group_col)[candidate_cols].mean().dropna(how="all")
    agg = agg.fillna(agg.median())
    if len(agg) < n_clusters:
        n_clusters = max(1, len(agg))

    scaled = StandardScaler().fit_transform(agg.values)
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)
    labels = km.fit_predict(scaled)

    out = agg.reset_index().copy()
    out["Cluster_ID"] = labels

    # Order cluster labels by cluster mean AQI for interpretability
    if TARGET_COL in out.columns:
        order = out.groupby("Cluster_ID")[TARGET_COL].mean().sort_values().index.tolist()
        rank_map = {cid: f"Regime {idx + 1}" for idx, cid in enumerate(order)}
        out["Pollution_Regime"] = out["Cluster_ID"].map(rank_map)

    return enrich_with_city_coordinates(out)
