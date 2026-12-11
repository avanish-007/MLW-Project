"""Simple next-day AQI forecast from the latest available city observations."""

import streamlit as st
import pandas as pd

from src.data_loader import load_air_quality, get_entity_col
from src.forecasting import forecast_entity_aqi, load_model_bundle, load_model_metadata
from src.preprocessing import assign_aqi_bucket, clean_air_quality_data

st.set_page_config(page_title="Tomorrow's AQI", page_icon="🔮", layout="wide")
st.title("🔮 Tomorrow’s AQI")
st.write("Choose a city. The app uses its latest recorded history automatically—no pollutant or previous-AQI values to type.")

uploaded = st.file_uploader("Optional: upload an updated daily city-history CSV", type=["csv"], help="Include City, Date (or Timestamp), and AQI. Pollutant columns are used when available.")

try:
    if uploaded is not None:
        raw = pd.read_csv(uploaded)
        if "Timestamp" not in raw.columns:
            date_col = "Date" if "Date" in raw.columns else None
            if date_col is None:
                raise ValueError("Uploaded data needs a Date or Timestamp column.")
            raw["Timestamp"] = pd.to_datetime(raw[date_col], errors="coerce")
        if "City" not in raw.columns or "AQI" not in raw.columns:
            raise ValueError("Uploaded data needs City and AQI columns.")
        raw["Timestamp"] = pd.to_datetime(raw["Timestamp"], errors="coerce")
    else:
        raw = load_air_quality(granularity="daily", scope="city")
    entity_col = get_entity_col(raw)
    clean, _ = clean_air_quality_data(raw, entity_col=entity_col)
    cities = sorted(clean[entity_col].dropna().astype(str).unique())
except Exception as exc:
    st.error(f"Could not load the city dataset: {exc}")
    st.stop()

if not cities:
    st.error("No cities with usable AQI history were found.")
    st.stop()

city = st.selectbox("City", cities)
history = clean[clean[entity_col].astype(str) == city].sort_values("Timestamp")
latest_date = pd.to_datetime(history["Timestamp"].max())
st.caption(f"Latest data available for {city}: {latest_date:%d %b %Y}. Forecast date: {(latest_date + pd.Timedelta(days=1)):%d %b %Y}.")

try:
    bundle = load_model_bundle()
    metadata = load_model_metadata()
except FileNotFoundError:
    st.warning("The next-day model has not been trained yet. From the project folder, run `python -m src.train_model --granularity daily --scope city --no-tune`.")
    st.stop()

if st.button("Predict next day’s AQI", type="primary", use_container_width=True):
    try:
        result = forecast_entity_aqi(clean, city, steps=1, model_bundle=bundle).iloc[0]
    except Exception as exc:
        st.error(f"Forecast could not be generated: {exc}")
        st.stop()
    value = float(result["Forecast_AQI"])
    bucket = str(assign_aqi_bucket([value]).iloc[0])
    color = {"Good":"#168a52", "Satisfactory":"#65a30d", "Moderate":"#d6a300", "Poor":"#e87524", "Very Poor":"#c43d3d", "Severe":"#7f1d1d"}.get(bucket, "#475569")
    st.markdown(f"<div style='padding:24px;border-radius:14px;background:{color};color:white;text-align:center'><div style='font-size:18px'>Predicted AQI for {(latest_date + pd.Timedelta(days=1)):%A, %d %B %Y}</div><div style='font-size:54px;font-weight:700'>{value:.0f}</div><div style='font-size:22px'>{bucket}</div></div>", unsafe_allow_html=True)
    st.caption(f"Historical holdout MAE: {metadata.get('best_model_test_regression', {}).get('MAE', 'not available')} AQI points · Model: {metadata.get('best_model_name', bundle.get('model_name', 'AQI model'))}")
    with st.expander("What data was used?"):
        st.write(f"The model used the latest recorded AQI and available pollutant readings through **{latest_date:%d %b %Y}**, plus recent history and calendar patterns.")

if uploaded is None:
    st.info("Forecasts are only as current as the dataset. The bundled city dataset ends in 2020; upload a recent daily history CSV to forecast from current conditions.")
