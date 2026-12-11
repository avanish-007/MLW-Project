"""Smart health and municipal mitigation advisories based on CPCB AQI tiers."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional

import pandas as pd

if __package__ in (None, ""):
    _PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)

from src.preprocessing import assign_aqi_bucket

_BUCKET_GUIDANCE: dict[str, dict[str, Any]] = {
    "Good": {
        "risk_level": "Minimal Risk",
        "color": "#2E8B57",
        "general_public": "Air quality is clean. Ideal conditions for all outdoor activities.",
        "sensitive_groups": "No special precautions required.",
        "mask_advice": "Not required.",
        "outdoor_activity": "Normal outdoor exercise and commuting recommended.",
    },
    "Satisfactory": {
        "risk_level": "Low Risk",
        "color": "#66BB6A",
        "general_public": "Acceptable air quality for most individuals.",
        "sensitive_groups": "Unusually sensitive respiratory patients should monitor mild symptoms.",
        "mask_advice": "Optional for highly sensitive individuals near busy roads.",
        "outdoor_activity": "Safe for normal outdoor activities.",
    },
    "Moderate": {
        "risk_level": "Moderate Risk",
        "color": "#FBC02D",
        "general_public": "Prolonged heavy outdoor exertion may cause minor breathing discomfort.",
        "sensitive_groups": "People with asthma, COPD, heart disease, children, and older adults should reduce prolonged outdoor exertion.",
        "mask_advice": "Consider N95/KN95 masks in high-traffic corridors.",
        "outdoor_activity": "Schedule vigorous workouts away from peak traffic hours.",
    },
    "Poor": {
        "risk_level": "High Risk",
        "color": "#FB8C00",
        "general_public": "Breathing discomfort likely on prolonged exposure; limit strenuous outdoor work.",
        "sensitive_groups": "Sensitive groups should stay indoors with windows closed and keep rescue inhalers accessible.",
        "mask_advice": "Wear a well-fitted N95/FFP2 mask outdoors.",
        "outdoor_activity": "Move physical exercise indoors; avoid morning/late-evening smog peaks.",
    },
    "Very Poor": {
        "risk_level": "Very High Risk",
        "color": "#E53935",
        "general_public": "Respiratory illness risk on prolonged exposure for all citizens.",
        "sensitive_groups": "High risk for cardiac and lung patients; avoid all outdoor exposure and use HEPA air purifiers indoors.",
        "mask_advice": "N95/N99 mask strongly advised for any unavoidable outdoor travel.",
        "outdoor_activity": "Cancel outdoor sports and school outdoor assemblies.",
    },
    "Severe": {
        "risk_level": "Emergency / Severe",
        "color": "#8E24AA",
        "general_public": "Health emergency conditions affecting even healthy individuals.",
        "sensitive_groups": "Strict indoor stay advised; seek medical care immediately upon wheezing, chest tightness, or dizziness.",
        "mask_advice": "Mandatory N95/N99 respirator if stepping outside.",
        "outdoor_activity": "Prohibit outdoor exertion; implement work-from-home and school closures where applicable.",
    },
}

_POLLUTANT_ACTIONS: dict[str, list[str]] = {
    "PM2.5": [
        "Enforce curbs on biomass/crop-residue and solid-waste open burning.",
        "Restrict older diesel commercial vehicles and promote public transit.",
        "Use indoor HEPA filtration and seal window gaps during peak haze hours.",
    ],
    "PM10": [
        "Deploy mechanized road sweeping and water sprinkling on unpaved stretches.",
        "Enforce dust-netting and wheel-washing compliance at construction sites.",
        "Pause non-essential excavation/demolition during Severe episodes.",
    ],
    "NO2": [
        "Optimize traffic signal synchronization to cut idling congestion.",
        "Encourage odd-even or low-emission zones near dense arterial corridors.",
    ],
    "CO": [
        "Conduct PUC emission checks and inspect traffic bottlenecks.",
        "Ensure proper indoor ventilation when using gas/biomass cooking fuels.",
    ],
    "SO2": [
        "Audit flue-gas desulfurization and stack compliance in nearby power/industrial units.",
        "Shift industrial boilers toward cleaner natural gas or low-sulfur fuels.",
    ],
    "O3": [
        "Schedule outdoor activity before noon or after sunset when photochemical ozone drops.",
        "Control precursor VOC and NOx emissions from fuel stations and solvents.",
    ],
}


def generate_advisory(
    aqi_value: float,
    dominant_pollutant: Optional[str] = None,
    entity_name: Optional[str] = None,
) -> dict[str, Any]:
    """Generate structured health and mitigation guidance for an AQI reading."""
    bucket = str(assign_aqi_bucket([float(aqi_value)]).iloc[0])
    template = _BUCKET_GUIDANCE.get(bucket, _BUCKET_GUIDANCE["Moderate"])

    actions = list(_POLLUTANT_ACTIONS.get(dominant_pollutant or "", []))
    if not actions:
        actions = [
            "Monitor hourly CPCB bulletins and limit unnecessary private vehicle trips.",
            "Promote dust suppression and strict checks on open waste burning.",
        ]

    return {
        "entity": entity_name or "Selected Location",
        "aqi": round(float(aqi_value), 2),
        "aqi_bucket": bucket,
        "dominant_pollutant": dominant_pollutant or "Mixed/Unknown",
        "risk_level": template["risk_level"],
        "color": template["color"],
        "general_public": template["general_public"],
        "sensitive_groups": template["sensitive_groups"],
        "mask_advice": template["mask_advice"],
        "outdoor_activity": template["outdoor_activity"],
        "mitigation_actions": actions,
    }


def generate_forecast_advisory(
    forecast_df: pd.DataFrame,
    dominant_pollutant: Optional[str] = None,
    entity_name: Optional[str] = None,
) -> dict[str, Any]:
    """Summarize advisory across a multi-step forecast horizon using peak AQI."""
    if forecast_df.empty:
        raise ValueError("forecast_df is empty.")

    peak_idx = forecast_df["Forecast_AQI"].idxmax()
    peak_row = forecast_df.loc[peak_idx]
    peak_aqi = float(peak_row["Forecast_AQI"])
    peak_time = str(peak_row["Timestamp"])

    adv = generate_advisory(
        aqi_value=peak_aqi,
        dominant_pollutant=dominant_pollutant,
        entity_name=entity_name,
    )
    adv["peak_forecast_timestamp"] = peak_time
    adv["mean_forecast_aqi"] = round(float(forecast_df["Forecast_AQI"].mean()), 2)
    adv["horizon_steps"] = int(len(forecast_df))
    return adv
