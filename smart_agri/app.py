import streamlit as st
from utils.ui import setup_page, hero, card
from utils.simulator import simulate_sensors
import plotly.express as px

setup_page("Home")
hero("🌾 AI-Powered Smart Agriculture System",
     "Crop recommendation · Disease detection · Yield & price forecasting · Weather-based irrigation · GenAI farming assistant")

st.sidebar.header("Farmer profile")
st.session_state["farmer"] = st.sidebar.text_input("Name", st.session_state.get("farmer", "Farmer"))
st.session_state["city"] = st.sidebar.text_input("Village / City", st.session_state.get("city", "Pune"))
st.session_state["lang"] = st.sidebar.selectbox("Language", ["English", "Hindi", "Marathi"],
                                                index=["English", "Hindi", "Marathi"].index(st.session_state.get("lang", "English")))
st.sidebar.info("Use the pages in the sidebar to open each module.")

c1, c2, c3 = st.columns(3)
with c1:
    card("🌱 Crop Recommendation", "ML model suggests the best crop from soil NPK, pH and climate.")
    card("📈 Yield Prediction", "Gradient-boosting regression estimates expected yield.")
with c2:
    card("🍃 Disease Detection", "Upload a leaf photo; a CNN identifies the disease and GenAI gives treatment.")
    card("💹 Market Prices", "Time-series forecast of crop prices to plan the selling time.")
with c3:
    card("🌦 Weather & Irrigation", "Live 7-day forecast, alerts and a daily irrigation schedule.")
    card("🤖 AI Assistant", "RAG chatbot in English / Hindi / Marathi.")

st.subheader("📡 Simulated smart-farm sensors (software replacement for IoT hardware)")
df = simulate_sensors(48, seed=7)
last = df.iloc[-1]
m = st.columns(4)
m[0].metric("Temperature", f"{last.temperature_c} °C")
m[1].metric("Humidity", f"{last.humidity_pct} %")
m[2].metric("Soil moisture", f"{last.soil_moisture_pct} %")
m[3].metric("Soil pH", f"{last.soil_ph}")
st.plotly_chart(px.line(df, x="time", y=["soil_moisture_pct", "humidity_pct", "temperature_c"],
                        title="Last 48 hours"), use_container_width=True)
st.caption("Swap `utils/simulator.py` for a real sensor feed later - every page already reads the same data shape.")
