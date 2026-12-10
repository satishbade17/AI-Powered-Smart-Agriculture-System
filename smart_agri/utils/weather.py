"""Weather data from the free Open-Meteo API (no API key needed), with an offline fallback."""
from __future__ import annotations

import numpy as np
import pandas as pd
import requests
import streamlit as st

GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"


def geocode(city: str) -> dict:
    r = requests.get(GEO_URL, params={"name": city, "count": 1, "language": "en"}, timeout=10)
    r.raise_for_status()
    res = (r.json().get("results") or [None])[0]
    if not res:
        raise ValueError(f"City '{city}' not found")
    place = ", ".join(x for x in (res.get("name"), res.get("admin1"), res.get("country")) if x)
    return {"place": place, "lat": res["latitude"], "lon": res["longitude"]}


def _forecast(lat: float, lon: float, days: int = 7) -> dict:
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m",
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,"
        "precipitation_probability_max,et0_fao_evapotranspiration,wind_speed_10m_max",
        "timezone": "auto",
        "forecast_days": days,
    }
    r = requests.get(FORECAST_URL, params=params, timeout=10)
    r.raise_for_status()
    j = r.json()
    cur, d = j["current"], j["daily"]
    daily = pd.DataFrame(
        {
            "date": pd.to_datetime(d["time"]),
            "tmax": d["temperature_2m_max"],
            "tmin": d["temperature_2m_min"],
            "rain": [x or 0.0 for x in d["precipitation_sum"]],
            "rain_prob": d["precipitation_probability_max"],
            "et0": [x or 0.0 for x in d["et0_fao_evapotranspiration"]],
            "wind": [x or 0.0 for x in d["wind_speed_10m_max"]],
        }
    )
    return {
        "current": {
            "temp": cur["temperature_2m"],
            "humidity": cur["relative_humidity_2m"],
            "rain": cur["precipitation"],
            "wind": cur["wind_speed_10m"],
        },
        "daily": daily,
    }


def simulated_forecast(days: int = 7, seed: int = 1) -> dict:
    """Plausible fake weather, used when the internet / API is not reachable."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(pd.Timestamp.now().normalize(), periods=days)
    rain = np.where(rng.random(days) < 0.35, rng.uniform(2, 40, days), 0.0)
    daily = pd.DataFrame(
        {
            "date": dates,
            "tmax": rng.uniform(30, 37, days).round(1),
            "tmin": rng.uniform(19, 24, days).round(1),
            "rain": rain.round(1),
            "rain_prob": np.where(rain > 0, rng.integers(50, 95, days), rng.integers(0, 25, days)),
            "et0": rng.uniform(3.5, 6.0, days).round(1),
            "wind": rng.uniform(6, 22, days).round(1),
        }
    )
    return {"current": {"temp": 29.0, "humidity": 62.0, "rain": 0.0, "wind": 10.0}, "daily": daily}


@st.cache_data(ttl=1800, show_spinner=False)
def get_weather(city: str) -> dict:
    """Return {'place', 'current', 'daily', 'simulated'} for a city name."""
    try:
        loc = geocode(city)
        data = _forecast(loc["lat"], loc["lon"])
        return {"place": loc["place"], **data, "simulated": False}
    except Exception as exc:  # offline, bad city name, API down ...
        data = simulated_forecast()
        return {"place": city, **data, "simulated": True, "error": str(exc)}
