"""Weather + geocoding via Open-Meteo (free, no API key)."""
import requests
import pandas as pd
import streamlit as st

GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"
WX_URL = "https://api.open-meteo.com/v1/forecast"


@st.cache_data(ttl=3600, show_spinner=False)
def geocode(city: str):
    r = requests.get(GEO_URL, params={"name": city, "count": 1}, timeout=10)
    r.raise_for_status()
    res = r.json().get("results")
    if not res:
        return None
    x = res[0]
    return {"name": f'{x["name"]}, {x.get("admin1", "")}', "lat": x["latitude"], "lon": x["longitude"]}


@st.cache_data(ttl=1800, show_spinner=False)
def get_forecast(lat: float, lon: float, days: int = 7):
    params = {
        "latitude": lat, "longitude": lon, "timezone": "auto", "forecast_days": days,
        "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation",
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,"
                 "precipitation_probability_max,et0_fao_evapotranspiration,wind_speed_10m_max",
    }
    r = requests.get(WX_URL, params=params, timeout=15)
    r.raise_for_status()
    j = r.json()
    daily = pd.DataFrame(j["daily"]).rename(columns={
        "time": "date", "temperature_2m_max": "t_max", "temperature_2m_min": "t_min",
        "precipitation_sum": "rain_mm", "precipitation_probability_max": "rain_prob",
        "et0_fao_evapotranspiration": "et0_mm", "wind_speed_10m_max": "wind_max"})
    return j["current"], daily
