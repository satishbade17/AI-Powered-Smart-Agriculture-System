import plotly.graph_objects as go
import streamlit as st
from utils.ui import setup_page, hero, card, alert
from utils.api import geocode, get_forecast
from utils.irrigation import irrigation_plan, weather_alerts, KC
from utils.simulator import simulate_sensors

setup_page("Weather & Irrigation", "🌦")
hero("🌦 Weather & Irrigation", "Live 7-day forecast (Open-Meteo), farm alerts and a daily irrigation schedule.")

city = st.text_input("Location", st.session_state.get("city", "Pune"))
crop = st.selectbox("Crop", sorted(KC), index=sorted(KC).index(st.session_state.get("last_crop", "wheat"))
                    if st.session_state.get("last_crop") in KC else 0)
sim = simulate_sensors(24, seed=7).iloc[-1]
moisture = st.slider("Soil moisture % (default = simulated sensor)", 0, 100, int(sim.soil_moisture_pct))

try:
    loc = geocode(city)
    if not loc:
        st.error("Location not found.")
        st.stop()
    cur, daily = get_forecast(loc["lat"], loc["lon"])
except Exception as e:
    st.error(f"Weather service unreachable: {e}")
    st.stop()

st.subheader(f"Now in {loc['name']}")
m = st.columns(4)
m[0].metric("Temperature", f"{cur['temperature_2m']} °C")
m[1].metric("Humidity", f"{cur['relative_humidity_2m']} %")
m[2].metric("Wind", f"{cur['wind_speed_10m']} km/h")
m[3].metric("Rain now", f"{cur['precipitation']} mm")

for kind, text in weather_alerts(daily):
    alert(kind, text)

fig = go.Figure()
fig.add_bar(x=daily.date, y=daily.rain_mm, name="Rain (mm)", marker_color="#42a5f5")
fig.add_scatter(x=daily.date, y=daily.t_max, name="Max °C", yaxis="y2", line=dict(color="#e53935"))
fig.add_scatter(x=daily.date, y=daily.t_min, name="Min °C", yaxis="y2", line=dict(color="#fb8c00"))
fig.update_layout(yaxis2=dict(overlaying="y", side="right"), title="7-day forecast", legend=dict(orientation="h"))
st.plotly_chart(fig, use_container_width=True)

st.subheader("💧 Irrigation schedule")
plan = irrigation_plan(daily, crop, moisture)
st.dataframe(plan, use_container_width=True, hide_index=True)
total = plan.irrigate_mm.sum()
card("Weekly water requirement", f"Irrigate about <b>{total:.0f} mm</b> this week "
                                 f"(≈ {total * 10:.0f} m³ per hectare).")
st.session_state["report_weather"] = {"Location": loc["name"], "Crop": crop,
                                      "Irrigation need (7 d)": f"{total:.0f} mm"}
st.session_state["report_location"] = loc["name"]
