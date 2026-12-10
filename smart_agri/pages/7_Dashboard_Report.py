import plotly.express as px
import streamlit as st
from utils.ui import setup_page, hero
from utils.db import read_history
from utils.pdf_report import build_report
from utils.simulator import simulate_sensors

setup_page("Dashboard & Report", "📊")
hero("📊 Dashboard & PDF Report", "History of predictions, sensor trends and a downloadable farm report.")

h = read_history()
c1, c2 = st.columns(2)
if h.empty:
    c1.info("No predictions yet - use the other pages first.")
else:
    c1.plotly_chart(px.pie(h, names="kind", title="Usage by module"), use_container_width=True)
    c2.dataframe(h.head(20), use_container_width=True, hide_index=True)

df = simulate_sensors(72, seed=7)
st.plotly_chart(px.line(df, x="time", y=["soil_moisture_pct", "temperature_c", "humidity_pct"],
                        title="Sensor trends (simulated)"), use_container_width=True)

st.subheader("Download farm report")
sections = {"Farm Sensors (latest)": df.iloc[-1].drop("time").to_dict()}
for key, title in [("report_crop", "Crop Recommendation"), ("report_disease", "Disease Detection"),
                   ("report_yield", "Yield Prediction"), ("report_weather", "Weather & Irrigation")]:
    if key in st.session_state:
        sections[title] = st.session_state[key]
pdf = build_report(st.session_state.get("farmer", "Farmer"),
                   st.session_state.get("report_location", st.session_state.get("city", "-")), sections)
st.download_button("⬇ Download PDF report", pdf, "smart_agri_report.pdf", "application/pdf", type="primary")
