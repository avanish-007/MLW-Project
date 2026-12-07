
import streamlit as st

# 1. Page configuration
st.set_page_config(
    page_title="AeroSense-AI",
    page_icon="🌍",
    layout="wide"
)

# 2. Main heading
st.title("🌍 AeroSense-AI")

st.subheader(
    "AI-Powered Air Quality Prediction and Forecasting Platform"
)

# 3. Introduction
st.markdown("""
Welcome to AeroSense-AI!

A smart environmental intelligence platform designed to
monitor air pollution, predict future AQI levels, identify
pollution hotspots and provide useful environmental insights.
""")

st.divider()

# 4. Project features
st.header("Explore Our Features")

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("📊 AQI Dashboard")
    st.write("Monitor air quality and pollutant levels.")

with col2:
    st.subheader("🔮 AQI Forecasting")
    st.write("Explore future air quality predictions.")

with col3:
    st.subheader("📍 Pollution Hotspots")
    st.write("Identify areas with higher pollution.")

col4, col5, col6 = st.columns(3)

with col4:
    st.subheader("🧠 Explainable AI")
    st.write("Understand the factors behind predictions.")

with col5:
    st.subheader("🎛️ What-If Simulator")
    st.write("Explore hypothetical pollution scenarios.")

with col6:
    st.subheader("💡 Smart Advisory")
    st.write("Get general AQI-based precautions.")

st.divider()

# 5. Navigation instructions
st.info(
    "Select any feature from the sidebar to explore AeroSense-AI."
)

# 6. Footer
st.caption("AeroSense-AI | Air Quality Intelligence Platform")
