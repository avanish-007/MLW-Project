
import streamlit as st
import pandas as pd
import numpy as np

from datetime import datetime, timedelta

# Page configuration
st.set_page_config(
    page_title="AQI Forecasting",
    page_icon="🔮",
    layout="wide"
)

# Page heading
st.title("🔮 AQI Forecasting")
st.write(
    "Predict future air quality levels and monitor "
    "possible pollution trends."
)

st.divider()

# Forecast controls
st.subheader("Forecast Configuration")

col1, col2, col3 = st.columns(3)

with col1:
    station = st.selectbox(
        "Select Monitoring Station",
        ["Station 1", "Station 2", "Station 3"]
    )

with col2:
    duration = st.selectbox(
        "Forecast Duration",
        ["24 Hours", "48 Hours", "72 Hours", "7 Days"]
    )

with col3:
    interval = st.selectbox(
        "Forecast Interval",
        ["Hourly", "Daily"]
    )

st.divider()

# Sample forecast data for UI testing
forecast_options = {
    "24 Hours": 24,
    "48 Hours": 48,
    "72 Hours": 72,
    "7 Days": 7
}

steps = forecast_options[duration]

if interval == "Hourly":
    steps = min(steps, 72)
    dates = [
        datetime.now() + timedelta(hours=i + 1)
        for i in range(steps)
    ]
else:
    steps = 7 if duration == "7 Days" else max(1, steps // 24)
    dates = [
        datetime.now() + timedelta(days=i + 1)
        for i in range(steps)
    ]

# Placeholder forecast values
np.random.seed(42)

predicted_aqi = np.maximum(
    0,
    120 + np.cumsum(np.random.normal(0, 4, steps))
)

forecast_df = pd.DataFrame({
    "Date": dates,
    "Predicted AQI": predicted_aqi
})

# Forecast summary
average_aqi = forecast_df["Predicted AQI"].mean()
maximum_aqi = forecast_df["Predicted AQI"].max()
minimum_aqi = forecast_df["Predicted AQI"].min()

st.subheader("Forecast Summary")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Average Predicted AQI",
    f"{average_aqi:.1f}"
)

col2.metric(
    "Maximum Predicted AQI",
    f"{maximum_aqi:.1f}"
)

col3.metric(
    "Minimum Predicted AQI",
    f"{minimum_aqi:.1f}"
)

st.divider()

# Forecast chart
st.subheader("Future AQI Prediction")

st.line_chart(
    forecast_df.set_index("Date")["Predicted AQI"]
)

# Forecast data
with st.expander("View Forecast Data"):
    st.dataframe(
        forecast_df,
        width="stretch"
    )

# Trend analysis
st.subheader("Forecast Trend")

if len(predicted_aqi) > 1:
    change = predicted_aqi[-1] - predicted_aqi[0]

    if change > 0:
        st.warning(
            f"Predicted AQI is increasing by {change:.1f} points."
        )
    elif change < 0:
        st.success(
            f"Predicted AQI is decreasing by {abs(change):.1f} points."
        )
    else:
        st.info("Predicted AQI is relatively stable.")

st.divider()

st.caption(
    "AeroSense-AI | AQI Forecasting Module"
)

st.info(
    "Prototype mode: Forecast values are simulated. "
    "Connect the trained forecasting model before using "
    "these values as actual predictions."
)
