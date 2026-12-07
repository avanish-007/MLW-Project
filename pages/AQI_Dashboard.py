
import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="AQI Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Air Quality Dashboard")

st.write(
    "Monitor air quality and pollutant levels."
)

st.divider()

# Dashboard filters
col1, col2 = st.columns(2)

with col1:
    city = st.selectbox(
        "Select City",
        ["All Cities"]
    )

with col2:
    period = st.selectbox(
        "Select Period",
        ["Last 7 Days", "Last 30 Days"]
    )

st.divider()

# Sample metrics for UI testing only
col1, col2, col3, col4 = st.columns(4)

col1.metric("AQI", "120")
col2.metric("PM2.5", "45 µg/m³")
col3.metric("PM10", "80 µg/m³")
col4.metric("NO2", "25 µg/m³")

st.subheader("Air Quality Overview")

st.info(
    "Dataset integration and live dashboard "
    "calculations will be added here."
)
