"""Rule-based irrigation advice and weather alerts."""
import pandas as pd

# Approx. crop coefficients (FAO-56 mid-season) used to estimate crop water need
KC = {"rice": 1.15, "wheat": 1.15, "maize": 1.2, "cotton": 1.15, "sugarcane": 1.25,
      "soybean": 1.15, "tomato": 1.15, "onion": 1.05, "chickpea": 1.0, "banana": 1.2}


def irrigation_plan(daily: pd.DataFrame, crop: str, soil_moisture_pct: float) -> pd.DataFrame:
    """Daily water balance: need = ET0*Kc; supply = effective rain (80%)."""
    kc = KC.get(crop.lower(), 1.1)
    df = daily.copy()
    df["crop_need_mm"] = (df["et0_mm"] * kc).round(1)
    df["eff_rain_mm"] = (df["rain_mm"] * 0.8).round(1)
    deficit = (df["crop_need_mm"] - df["eff_rain_mm"]).clip(lower=0)
    # drier soil -> irrigate more of the deficit
    factor = 1.0 if soil_moisture_pct < 30 else 0.6 if soil_moisture_pct < 50 else 0.3
    df["irrigate_mm"] = (deficit * factor).round(1)
    df["advice"] = df.apply(lambda r: "Skip - rain expected" if r.rain_prob >= 70 and r.rain_mm >= 5
                            else ("Irrigate" if r.irrigate_mm >= 2 else "Optional"), axis=1)
    return df[["date", "rain_mm", "rain_prob", "crop_need_mm", "irrigate_mm", "advice"]]


def weather_alerts(daily: pd.DataFrame):
    alerts = []
    for _, r in daily.iterrows():
        if r.rain_mm >= 50:
            alerts.append(("bad", f"{r.date}: heavy rain ({r.rain_mm} mm) - ensure drainage, delay spraying."))
        if r.t_max >= 40:
            alerts.append(("bad", f"{r.date}: heat wave ({r.t_max} C) - irrigate in the evening, mulch."))
        if r.t_min <= 5:
            alerts.append(("warn", f"{r.date}: cold night ({r.t_min} C) - frost risk for sensitive crops."))
        if r.wind_max >= 40:
            alerts.append(("warn", f"{r.date}: strong wind ({r.wind_max} km/h) - avoid spraying."))
    return alerts
