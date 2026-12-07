
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

st.set_page_config(
    page_title="What-If Simulator",
    page_icon="🎛️",
    layout="wide"
)

st.title("🎛️ What-If Pollution Simulator")

st.write(
    "Experiment with different pollutant concentrations "
    "and observe their estimated impact on air quality."
)

st.divider()

st.subheader("1. Adjust Pollutant Concentrations")

col1, col2 = st.columns(2)

with col1:
    pm25 = st.slider("PM2.5 (µg/m³)", 0, 500, 80)
    pm10 = st.slider("PM10 (µg/m³)", 0, 600, 120)
    no2 = st.slider("NO2 (µg/m³)", 0, 300, 40)

with col2:
    so2 = st.slider("SO2 (µg/m³)", 0, 300, 20)
    co = st.slider("CO (mg/m³)", 0, 20, 2)
    o3 = st.slider("O3 (µg/m³)", 0, 300, 50)

st.divider()

# Illustrative AQI estimation formula.
# Replace this with the trained model during integration.
def estimate_aqi(pm25, pm10, no2, so2, co, o3):
    estimated = (
        pm25 * 0.45
        + pm10 * 0.25
        + no2 * 0.10
        + so2 * 0.05
        + co * 3
        + o3 * 0.10
    )
    return min(500, max(0, estimated))

def get_category(aqi):
    if aqi <= 50:
        return "Good"
    elif aqi <= 100:
        return "Satisfactory"
    elif aqi <= 200:
        return "Moderate"
    elif aqi <= 300:
        return "Poor"
    elif aqi <= 400:
        return "Very Poor"
    return "Severe"

simulated_aqi = estimate_aqi(
    pm25, pm10, no2, so2, co, o3
)

category = get_category(simulated_aqi)

# Baseline values for comparison
baseline_aqi = estimate_aqi(80, 120, 40, 20, 2, 50)

st.subheader("2. Simulation Results")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Estimated AQI",
    f"{simulated_aqi:.1f}"
)

col2.metric(
    "AQI Category",
    category
)

difference = simulated_aqi - baseline_aqi

col3.metric(
    "Change from Baseline",
    f"{difference:+.1f}",
    delta=f"{difference:+.1f}"
)

st.divider()

# Comparison chart
st.subheader("3. Baseline vs Simulated AQI")

comparison_df = pd.DataFrame({
    "Scenario": ["Baseline", "Simulated"],
    "AQI": [baseline_aqi, simulated_aqi]
})

fig = go.Figure()

fig.add_trace(go.Bar(
    x=comparison_df["Scenario"],
    y=comparison_df["AQI"],
    text=comparison_df["AQI"].round(1),
    textposition="auto"
))

fig.update_layout(
    title="AQI Scenario Comparison",
    yaxis_title="Estimated AQI",
    xaxis_title="Scenario"
)

st.plotly_chart(
    fig,
    width="stretch",
    key="simulator_comparison"
)

st.divider()

# Pollutant summary
st.subheader("4. Selected Pollutant Values")

pollutant_df = pd.DataFrame({
    "Pollutant": ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3"],
    "Concentration": [pm25, pm10, no2, so2, co, o3]
})

st.dataframe(
    pollutant_df,
    width="stretch"
)

st.divider()

st.subheader("5. Simulation Interpretation")

if difference > 0:
    st.warning(
        "The simulated AQI estimate is higher than the baseline."
    )
elif difference < 0:
    st.success(
        "The simulated AQI estimate is lower than the baseline."
    )
else:
    st.info(
        "The simulated AQI estimate is equal to the baseline."
    )

st.info(
    "Prototype mode: This page uses an illustrative mathematical "
    "formula, not your trained ML model. Results are hypothetical "
    "and do not establish causal relationships between pollutants."
)

st.caption("AeroSense-AI | What-If Simulation Module")
