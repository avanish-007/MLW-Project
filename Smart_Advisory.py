
import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Smart Advisory",
    page_icon="💡",
    layout="wide"
)

st.title("💡 Smart Air Quality Advisory")
st.write(
    "Get recommendations and precautionary guidance "
    "based on the current or selected AQI level."
)

st.divider()

# AQI input
st.subheader("1. Air Quality Assessment")

aqi = st.number_input(
    "Enter AQI value",
    min_value=0,
    max_value=500,
    value=100,
    step=1
)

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
    return "Severe"

category = get_aqi_category(aqi)

st.divider()

# AQI summary
st.subheader("2. Air Quality Status")

col1, col2 = st.columns(2)

col1.metric("AQI Value", aqi)
col2.metric("AQI Category", category)

st.divider()

# Advisory logic
st.subheader("3. Smart Recommendations")

if aqi <= 50:
    st.success("Air quality is good.")

    recommendations = [
        "Outdoor activities can generally continue as usual.",
        "Maintain normal daily routines.",
        "Continue monitoring air quality updates."
    ]

elif aqi <= 100:
    st.info("Air quality is satisfactory.")

    recommendations = [
        "Most people can continue normal outdoor activities.",
        "People unusually sensitive to air pollution should monitor symptoms.",
        "Reduce prolonged outdoor exertion if discomfort occurs."
    ]

elif aqi <= 200:
    st.warning("Air quality is moderate.")

    recommendations = [
        "Sensitive individuals should reduce prolonged outdoor exertion.",
        "Children, older adults and people with respiratory conditions should take precautions.",
        "Consider indoor activities if pollution-related symptoms occur."
    ]

elif aqi <= 300:
    st.warning("Air quality is poor.")

    recommendations = [
        "Reduce prolonged outdoor physical activity.",
        "Sensitive groups should avoid strenuous outdoor activities.",
        "Keep windows closed when outdoor air quality is poor, if indoor conditions permit.",
        "Follow local health advisories."
    ]

elif aqi <= 400:
    st.error("Air quality is very poor.")

    recommendations = [
        "Avoid prolonged outdoor exertion.",
        "Sensitive individuals should remain indoors when possible.",
        "Use a well-fitted particulate respirator outdoors if exposure cannot be avoided.",
        "Follow official pollution and health advisories."
    ]

else:
    st.error("Air quality is severe.")

    recommendations = [
        "Avoid outdoor physical activity.",
        "Remain indoors in cleaner air where possible.",
        "Use appropriate respiratory protection if going outside is unavoidable.",
        "Follow official emergency and public-health instructions."
    ]

for recommendation in recommendations:
    st.markdown(f"- {recommendation}")

st.divider()

# Sensitive groups
st.subheader("4. Guidance for Sensitive Groups")

sensitive_groups = pd.DataFrame({
    "Group": [
        "Children",
        "Older Adults",
        "People with Asthma",
        "People with Heart Conditions"
    ],
    "Precaution": [
        "Limit strenuous outdoor activity during elevated pollution.",
        "Monitor symptoms and reduce exposure.",
        "Follow prescribed asthma management plans.",
        "Avoid strenuous outdoor exertion when air quality is poor."
    ]
})

st.dataframe(
    sensitive_groups,
    width="stretch"
)

st.divider()

# Outdoor activity recommendation
st.subheader("5. Outdoor Activity Recommendation")

if aqi <= 100:
    st.success("Normal outdoor activities are generally suitable.")
elif aqi <= 200:
    st.info("Sensitive individuals should limit prolonged outdoor exercise.")
else:
    st.warning("Prefer indoor activities and reduce outdoor exposure.")

st.divider()

# Health disclaimer
st.caption(
    "AeroSense-AI | Smart Advisory Module"
)

st.info(
    "These are general precautionary recommendations, not medical "
    "advice. AQI categories and health guidance should be aligned "
    "with the applicable official air-quality standard. Follow "
    "local public-health advisories."
)
