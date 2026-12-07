import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="Pollution Hotspots",
    page_icon="📍",
    layout="wide"
)

st.title("📍 Pollution Hotspot Detection")
st.write(
    "Identify areas with elevated pollution levels "
    "and compare air quality across monitoring stations."
)

st.divider()

# Sample station data (replace with actual dataset later)
data = {
    "Station": [
        "Station 1",
        "Station 2",
        "Station 3",
        "Station 4",
        "Station 5"
    ],
    "City": [
        "Delhi",
        "Mumbai",
        "Bhubaneswar",
        "Kolkata",
        "Chennai"
    ],
    "Latitude": [
        28.6139, 19.0760, 20.2961, 22.5726, 13.0827
    ],
    "Longitude": [
        77.2090, 72.8777, 85.8245, 88.3639, 80.2707
    ],
    "AQI": [285, 145, 95, 210, 75]
}

df = pd.DataFrame(data)

# AQI category
def get_aqi_category(aqi):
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
    else:
        return "Severe"

df["Category"] = df["AQI"].apply(get_aqi_category)

st.subheader("Station Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Stations", len(df))
col2.metric("Highest AQI", df["AQI"].max())
col3.metric("Average AQI", round(df["AQI"].mean(), 1))

st.divider()

# Station selection
st.subheader("Select City")

selected_city = st.selectbox(
    "Choose a city",
    ["All Cities"] + sorted(df["City"].unique().tolist())
)

if selected_city != "All Cities":
    filtered_df = df[df["City"] == selected_city]
else:
    filtered_df = df

# AQI comparison
st.subheader("AQI Comparison Across Stations")

fig = px.bar(
    filtered_df,
    x="Station",
    y="AQI",
    color="Category",
    hover_data=["City"],
    title="Air Quality Index by Monitoring Station"
)

st.plotly_chart(
    fig,
    width="stretch",
    key="aqi_comparison_chart"
)

st.divider()

# Hotspot ranking
st.subheader("🚨 Most Polluted Locations")

hotspots = filtered_df.sort_values(
    by="AQI",
    ascending=False
)

st.dataframe(
    hotspots[["Station", "City", "AQI", "Category"]],
    width="stretch"
)

st.divider()

# Map visualization
st.subheader("Geographical Pollution Distribution")

fig_map = px.scatter_map(
    filtered_df,
    lat="Latitude",
    lon="Longitude",
    color="Category",
    size="AQI",
    hover_name="Station",
    hover_data=["City", "AQI"],
    zoom=3,
    height=500,
    map_style="open-street-map"
)

st.plotly_chart(
    fig_map,
    width="stretch",
    key="pollution_hotspot_map"
)


st.info(
    "Prototype mode: The displayed station locations and AQI "
    "values are sample data. Connect your actual monitoring "
    "station datasets to identify real pollution hotspots."
)

st.caption("AeroSense-AI | Pollution Hotspot Detection")
