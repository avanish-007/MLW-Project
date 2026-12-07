
import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="Explainable AI",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Explainable AI")
st.write(
    "Understand how different environmental factors "
    "influence the AQI prediction made by our ML model."
)

st.divider()

# Illustrative feature importance
importance_data = pd.DataFrame({
    "Feature": [
        "PM2.5",
        "PM10",
        "NO2",
        "CO",
        "SO2",
        "O3"
    ],
    "Importance": [0.35, 0.25, 0.16, 0.11, 0.08, 0.05]
})

st.subheader("1. Feature Importance")

st.write(
    "This chart illustrates the relative contribution "
    "of different pollutant features to model predictions."
)

fig = px.bar(
    importance_data.sort_values("Importance"),
    x="Importance",
    y="Feature",
    orientation="h",
    title="Illustrative Feature Importance",
    labels={"Importance": "Relative Importance"}
)

st.plotly_chart(
    fig,
    width="stretch",
    key="feature_importance_chart"
)

st.divider()

# Pollutant information
st.subheader("2. Understand Pollutant Contributions")

selected_feature = st.selectbox(
    "Select a pollutant",
    ["PM2.5", "PM10", "NO2", "CO", "SO2", "O3"]
)

explanations = {
    "PM2.5": "Fine particulate matter can significantly affect air quality.",
    "PM10": "Coarse particulate matter contributes to atmospheric pollution.",
    "NO2": "Nitrogen dioxide is commonly associated with combustion emissions.",
    "CO": "Carbon monoxide is produced by incomplete combustion.",
    "SO2": "Sulphur dioxide is associated with fuel combustion and industrial activity.",
    "O3": "Ground-level ozone is formed through atmospheric chemical reactions."
}

st.info(explanations[selected_feature])

st.divider()

# Feature importance table
st.subheader("3. Feature Importance Details")

st.dataframe(
    importance_data.sort_values(
        "Importance",
        ascending=False
    ),
    width="stretch"
)

st.divider()

# Model explanation
st.subheader("4. How Explainable AI Works")

st.markdown("""
- **Feature Importance:** Identifies which input variables
  influence model predictions most.
- **SHAP:** Explains how individual features contribute
  to a particular prediction.
- **Prediction Transparency:** Helps users understand
  the factors behind an AQI estimate.
""")

st.warning(
    "Prototype mode: Feature importance values are illustrative, "
    "not calculated from your trained model. Actual SHAP "
    "explanations will be integrated with the saved model."
)

st.caption("AeroSense-AI | Explainable AI Module")
