"""Data loading utilities for AeroSense-AI.

Supports all five CPCB India Air Quality CSV files (city_day, city_hour,
station_day, station_hour, stations) as well as optional project aliases
(air_quality_data.csv, station_locations.csv).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Literal, Optional

import pandas as pd

Granularity = Literal["daily", "hourly"]
Scope = Literal["city", "station"]

POLLUTANT_COLS: list[str] = [
    "PM2.5",
    "PM10",
    "NO",
    "NO2",
    "NOx",
    "NH3",
    "CO",
    "SO2",
    "O3",
    "Benzene",
    "Toluene",
    "Xylene",
]

TARGET_COL: str = "AQI"
BUCKET_COL: str = "AQI_Bucket"

CPCB_BUCKET_ORDER: list[str] = [
    "Good",
    "Satisfactory",
    "Moderate",
    "Poor",
    "Very Poor",
    "Severe",
]

DEFAULT_EXTERNAL_DATA_DIR = Path(
    r"C:\Users\SAMBIT KUMAR TUNGA\OneDrive\Desktop\Aerosense Ai"
)

_FILE_CANDIDATES: dict[tuple[Scope, Granularity], list[str]] = {
    ("city", "daily"): ["city_day.csv", "air_quality_data.csv"],
    ("city", "hourly"): ["city_hour.csv"],
    ("station", "daily"): ["station_day.csv"],
    ("station", "hourly"): ["station_hour.csv"],
}

_STATION_FILE_CANDIDATES: list[str] = ["stations.csv", "station_locations.csv"]


def resolve_data_dir(data_dir: Optional[str | Path] = None) -> Path:
    """Resolve the directory containing the air quality CSV files."""
    if data_dir is not None:
        p = Path(data_dir)
        if p.exists():
            return p
        raise FileNotFoundError(f"Specified data_dir does not exist: {p}")

    env_dir = os.environ.get("AEROSENSE_DATA_DIR")
    if env_dir and Path(env_dir).exists():
        return Path(env_dir)

    project_root = Path(__file__).resolve().parent.parent
    candidates = [
    project_root / "dataset",
    project_root / "datasets",
    project_root,
    project_root / "src",
    DEFAULT_EXTERNAL_DATA_DIR / "dataset",
    DEFAULT_EXTERNAL_DATA_DIR / "datasets",
    DEFAULT_EXTERNAL_DATA_DIR,
    DEFAULT_EXTERNAL_DATA_DIR / "src",
]
    for candidate in candidates:
        if candidate.exists() and any(candidate.glob("*.csv")):
            return candidate

    raise FileNotFoundError(
        "Could not locate dataset directory containing CSV files. Pass `data_dir`, "
        "set AEROSENSE_DATA_DIR, or place CSVs inside `datasets/`."
    )


def _find_file(base_dir: Path, candidates: list[str]) -> Path:
    for name in candidates:
        candidate = base_dir / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"None of {candidates} found in {base_dir}."
    )


def load_stations(data_dir: Optional[str | Path] = None) -> pd.DataFrame:
    """Load station metadata (`stations.csv` or `station_locations.csv`)."""
    base_dir = resolve_data_dir(data_dir)
    path = _find_file(base_dir, _STATION_FILE_CANDIDATES)
    df = pd.read_csv(path)
    if "Status" in df.columns:
        df["Status"] = df["Status"].fillna("Unknown")
    return df


def load_air_quality(
    granularity: Granularity = "daily",
    scope: Scope = "city",
    data_dir: Optional[str | Path] = None,
    merge_stations: bool = True,
    cities: Optional[Iterable[str]] = None,
    station_ids: Optional[Iterable[str]] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    nrows: Optional[int] = None,
) -> pd.DataFrame:
    """Load city-level or station-level air quality observations.

    Standardizes the time column into `Timestamp` (datetime64[ns]) while
    preserving the original `Date`/`Datetime` column if present, and sorts
    chronologically by entity and timestamp.
    """
    if granularity not in ("daily", "hourly"):
        raise ValueError(f"Invalid granularity: {granularity}")
    if scope not in ("city", "station"):
        raise ValueError(f"Invalid scope: {scope}")

    base_dir = resolve_data_dir(data_dir)
    csv_path = _find_file(base_dir, _FILE_CANDIDATES[(scope, granularity)])

    df = pd.read_csv(csv_path, nrows=nrows, low_memory=False)

    time_col = "Datetime" if "Datetime" in df.columns else "Date"
    df["Timestamp"] = pd.to_datetime(df[time_col], errors="coerce")
    df = df.dropna(subset=["Timestamp"])

    if scope == "station" and merge_stations:
        try:
            stations_df = load_stations(base_dir)
            merge_cols = [
                c for c in ["StationId", "StationName", "City", "State", "Status"]
                if c in stations_df.columns
            ]
            df = df.merge(stations_df[merge_cols], on="StationId", how="left")
        except FileNotFoundError:
            pass

    if cities is not None and "City" in df.columns:
        city_set = {c.strip() for c in cities}
        df = df[df["City"].isin(city_set)]

    if station_ids is not None and "StationId" in df.columns:
        station_set = {s.strip() for s in station_ids}
        df = df[df["StationId"].isin(station_set)]

    if start_date is not None:
        df = df[df["Timestamp"] >= pd.to_datetime(start_date)]
    if end_date is not None:
        df = df[df["Timestamp"] <= pd.to_datetime(end_date)]

    entity_col = "StationId" if scope == "station" else "City"
    if entity_col in df.columns:
        df = df.sort_values([entity_col, "Timestamp"]).reset_index(drop=True)
    else:
        df = df.sort_values("Timestamp").reset_index(drop=True)

    return df


def get_entity_col(df: pd.DataFrame, prefer_station: bool = False) -> str:
    """Return the primary grouping entity column (`StationId` or `City`)."""
    if prefer_station and "StationId" in df.columns:
        return "StationId"
    if "StationId" in df.columns and "City" not in df.columns:
        return "StationId"
    if "City" in df.columns:
        return "City"
    if "StationId" in df.columns:
        return "StationId"
    raise KeyError("DataFrame contains neither 'City' nor 'StationId'.")


def get_data_summary(df: pd.DataFrame) -> dict:
    """Compute a structured EDA summary dictionary for dashboards and reports."""
    n_rows, n_cols = df.shape
    missing_counts = df.isna().sum()
    missing_pct = (missing_counts / max(n_rows, 1) * 100).round(2)

    summary: dict = {
        "rows": int(n_rows),
        "columns": int(n_cols),
        "duplicate_rows": int(df.duplicated().sum()),
        "start_timestamp": str(df["Timestamp"].min()) if "Timestamp" in df.columns else None,
        "end_timestamp": str(df["Timestamp"].max()) if "Timestamp" in df.columns else None,
        "unique_cities": int(df["City"].nunique()) if "City" in df.columns else 0,
        "unique_stations": int(df["StationId"].nunique()) if "StationId" in df.columns else 0,
        "missing_counts": {k: int(v) for k, v in missing_counts.items()},
        "missing_pct": {k: float(v) for k, v in missing_pct.items()},
    }

    if BUCKET_COL in df.columns:
        vc = df[BUCKET_COL].value_counts(dropna=True)
        summary["aqi_bucket_distribution"] = {str(k): int(v) for k, v in vc.items()}

    if TARGET_COL in df.columns:
        aqi = df[TARGET_COL].dropna()
        if not aqi.empty:
            summary["aqi_stats"] = {
                "count": int(aqi.count()),
                "mean": round(float(aqi.mean()), 2),
                "median": round(float(aqi.median()), 2),
                "std": round(float(aqi.std()), 2),
                "min": round(float(aqi.min()), 2),
                "max": round(float(aqi.max()), 2),
            }

    return summary
