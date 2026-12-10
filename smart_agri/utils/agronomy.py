"""Agronomy knowledge and rule-based logic shared by the app and the training scripts.

Everything here is plain Python (no Streamlit), so it can be unit-tested and reused.
"""
from __future__ import annotations

import pandas as pd

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

# crop: (N, P, K, temperature C, humidity %, soil pH, rainfall mm)
# Approximate ideal conditions, in the same units as the popular Kaggle
# "Crop Recommendation Dataset" (22 crops, 7 features).
_MEANS = {
    "rice": (80, 48, 40, 23.7, 82, 6.4, 236),
    "maize": (78, 48, 20, 22.4, 65, 6.2, 85),
    "chickpea": (40, 68, 80, 18.9, 17, 7.3, 80),
    "kidneybeans": (21, 68, 20, 20.0, 22, 5.7, 106),
    "pigeonpeas": (21, 68, 20, 27.7, 48, 5.8, 149),
    "mothbeans": (21, 48, 20, 28.2, 53, 6.8, 51),
    "mungbean": (21, 47, 20, 28.5, 85, 6.7, 48),
    "blackgram": (40, 68, 19, 30.0, 65, 7.1, 68),
    "lentil": (19, 68, 19, 24.5, 65, 6.9, 46),
    "pomegranate": (19, 19, 40, 21.8, 90, 6.4, 108),
    "banana": (100, 82, 50, 27.4, 80, 6.0, 105),
    "mango": (20, 27, 30, 31.2, 50, 5.8, 95),
    "grapes": (23, 133, 200, 23.8, 82, 6.0, 70),
    "watermelon": (99, 17, 50, 25.6, 85, 6.5, 50),
    "muskmelon": (100, 17, 50, 28.7, 92, 6.4, 25),
    "apple": (21, 134, 200, 22.6, 92, 5.9, 113),
    "orange": (20, 17, 10, 22.8, 92, 7.0, 110),
    "papaya": (50, 59, 50, 33.7, 92, 6.7, 143),
    "coconut": (22, 17, 30, 27.4, 95, 6.0, 175),
    "cotton": (118, 46, 20, 24.0, 80, 6.9, 80),
    "jute": (78, 46, 40, 25.0, 80, 6.7, 175),
    "coffee": (101, 28, 30, 25.5, 59, 6.8, 158),
}


def _std(feature: str, mean: float) -> float:
    if feature in ("N", "P"):
        return max(4.0, 0.15 * mean)
    if feature == "K":
        return max(3.0, 0.12 * mean)
    if feature == "temperature":
        return 2.5
    if feature == "humidity":
        return 5.0
    if feature == "ph":
        return 0.45
    return max(10.0, 0.2 * mean)  # rainfall


# crop -> {feature: (mean, std)}
CROP_PROFILES = {
    crop: {f: (m, _std(f, m)) for f, m in zip(FEATURES, vals)}
    for crop, vals in _MEANS.items()
}

CROP_INFO = {
    "rice": ("Kharif", "High", "100-150 days", "Keep 2-5 cm standing water early on; transplant 20-25 day old seedlings."),
    "maize": ("Kharif / Rabi", "Medium", "90-120 days", "Needs well-drained soil; very sensitive to waterlogging and to drought at tasselling."),
    "chickpea": ("Rabi", "Low", "95-120 days", "Avoid over-irrigation; treat seed with Trichoderma to reduce wilt."),
    "kidneybeans": ("Kharif / Rabi (hills)", "Medium", "90-120 days", "Prefers cool, well-drained loam; provide support for climbing types."),
    "pigeonpeas": ("Kharif", "Low-Medium", "150-200 days", "Intercrop with soybean or sorghum; watch for pod borer and wilt."),
    "mothbeans": ("Kharif", "Low", "60-75 days", "Very drought hardy; suits light sandy soils in dry regions."),
    "mungbean": ("Kharif / Summer", "Low-Medium", "60-70 days", "Short duration; fits between two main crops. Watch for yellow mosaic virus."),
    "blackgram": ("Kharif / Summer", "Medium", "70-90 days", "Inoculate seed with Rhizobium; control whitefly early."),
    "lentil": ("Rabi", "Low", "100-120 days", "Sow on residual moisture; one or two light irrigations are enough."),
    "pomegranate": ("Perennial", "Low-Medium", "5-6 months flower-to-fruit", "Drip irrigation and mulching; avoid irregular watering to prevent fruit cracking."),
    "banana": ("Perennial", "High", "11-14 months", "Use tissue-culture plants, drip with fertigation, and mulch to save water."),
    "mango": ("Perennial", "Low-Medium", "3-5 years to first crop", "Avoid irrigation during flowering; manage hoppers and powdery mildew."),
    "grapes": ("Perennial", "Medium", "Pruning to harvest 120-150 days", "Needs trellising and careful canopy management; downy mildew is the main threat."),
    "watermelon": ("Summer", "Medium", "80-100 days", "Sandy loam with good drainage; use mulch and drip."),
    "muskmelon": ("Summer", "Medium", "80-90 days", "Reduce irrigation near ripening to improve sweetness."),
    "apple": ("Perennial (temperate)", "Medium", "Fruits in 4-6 years", "Needs enough winter chilling hours; manage scab with timely sprays."),
    "orange": ("Perennial", "Medium", "Fruits in 3-4 years", "Avoid waterlogging; control citrus psylla to prevent greening disease."),
    "papaya": ("Year-round", "Medium", "9-12 months", "Does not tolerate waterlogging; control papaya ringspot virus vectors."),
    "coconut": ("Perennial", "High", "Fruits in 5-6 years", "Basin irrigation or drip in summer; apply organic manure every year."),
    "cotton": ("Kharif", "Medium", "150-180 days", "Follow IPM for pink bollworm and sucking pests; avoid excess nitrogen."),
    "jute": ("Kharif", "High", "120-150 days", "Needs warm humid weather; retting needs clean slow-moving water."),
    "coffee": ("Perennial", "Medium", "Fruits in 3-4 years", "Grow under shade trees; prune regularly and manage berry borer."),
}


# ---------------------------------------------------------------- fertilizer
def fertilizer_advice(crop: str, n: float, p: float, k: float, ph: float) -> list[dict]:
    """Compare soil NPK with the crop's ideal profile and suggest indicative fertilizer doses."""
    prof = CROP_PROFILES[crop]
    sources = [
        ("N", "Nitrogen", n, "Urea (46% N)", 0.46),
        ("P", "Phosphorus", p, "DAP (46% P2O5)", 0.46),
        ("K", "Potassium", k, "MOP (60% K2O)", 0.60),
    ]
    rows = []
    for key, name, cur, source, frac in sources:
        ideal = prof[key][0]
        gap = ideal - cur
        if gap > 0.15 * ideal:
            status = "Low"
            rec = f"Apply about {gap / frac:.0f} kg/ha of {source}"
        elif gap < -0.30 * ideal:
            status = "High"
            rec = "Skip this nutrient for now"
        else:
            status = "Adequate"
            rec = "Maintenance dose only"
        rows.append(
            {"Nutrient": name, "Soil value": round(cur, 1), "Ideal": round(ideal, 1), "Status": status, "Recommendation": rec}
        )

    if ph < 5.5:
        ph_status, ph_rec = "Acidic", "Apply agricultural lime (about 2-4 q/ha, confirm with a soil test)"
    elif ph > 7.8:
        ph_status, ph_rec = "Alkaline", "Add gypsum or sulphur and plenty of organic matter"
    else:
        ph_status, ph_rec = "Good", "No correction needed"
    rows.append(
        {"Nutrient": "Soil pH", "Soil value": round(ph, 2), "Ideal": round(prof["ph"][0], 2), "Status": ph_status, "Recommendation": ph_rec}
    )
    return rows


# ---------------------------------------------------------------- irrigation
STAGE_KC = {"Initial": 0.4, "Development": 0.8, "Mid-season": 1.1, "Late-season": 0.75}
ACRE_LITRES_PER_MM = 4047  # 1 mm of water over 1 acre


def _clean_prob(p) -> float:
    return 100.0 if p is None or p != p else float(p)


def irrigation_advice(
    et0: list[float],
    rain: list[float],
    rain_prob: list[float],
    soil_moisture: float,
    stage: str,
    days: int = 3,
    acres: float = 1.0,
) -> dict:
    """Simple FAO-style water balance: crop water use + soil deficit - effective rain."""
    kc = STAGE_KC[stage]
    n = max(1, min(days, len(et0)))
    crop_et = float(sum(et0[:n])) * kc
    eff_rain = sum(0.8 * float(r) * _clean_prob(p) / 100 for r, p in zip(rain[:n], rain_prob[:n]))
    deficit = max(0.0, 35.0 - soil_moisture) * 3.0  # ~3 mm water per 1% moisture in a 30 cm root zone
    net = max(0.0, crop_et + deficit - eff_rain)

    if net < 5:
        decision, level = "No irrigation needed", "success"
    elif net < 20:
        decision, level = "Light irrigation", "info"
    elif net < 40:
        decision, level = "Moderate irrigation", "warning"
    else:
        decision, level = "Heavy irrigation - split into two rounds", "warning"

    tips = []
    if soil_moisture <= 15:
        tips.append("Soil is close to wilting point - irrigate today.")
    if eff_rain >= crop_et + deficit and eff_rain > 5:
        decision, level = "Skip irrigation - rain is expected", "success"
        tips.append("Delay the next irrigation and check soil moisture after the rain.")
    tips.append("Irrigate early morning or late evening to reduce evaporation losses.")
    tips.append("Mulching and drip irrigation can cut water use by 30-50%.")

    return {
        "crop_et": crop_et,
        "eff_rain": eff_rain,
        "deficit": deficit,
        "net_mm": net,
        "litres": net * ACRE_LITRES_PER_MM * acres,
        "decision": decision,
        "level": level,
        "tips": tips,
    }


def weather_alerts(daily: pd.DataFrame) -> list[tuple[str, str]]:
    """Return a list of (level, message) alerts from a daily forecast frame."""
    alerts: list[tuple[str, str]] = []
    for _, r in daily.iterrows():
        d = pd.to_datetime(r["date"]).strftime("%a %d %b")
        if r["rain"] >= 64.5:
            alerts.append(("error", f"{d}: heavy rain ({r['rain']:.0f} mm). Clear drains and postpone spraying and fertilizer."))
        elif r["rain"] >= 30:
            alerts.append(("warning", f"{d}: moderate to heavy rain ({r['rain']:.0f} mm). Avoid irrigation and spraying."))
        if r["tmax"] >= 45:
            alerts.append(("error", f"{d}: severe heat ({r['tmax']:.0f} C). Irrigate lightly and protect nurseries."))
        elif r["tmax"] >= 40:
            alerts.append(("warning", f"{d}: heat stress risk ({r['tmax']:.0f} C). Irrigate in the evening and mulch."))
        if r["tmin"] <= 2:
            alerts.append(("error", f"{d}: frost risk ({r['tmin']:.0f} C). Light irrigation or smoke cover can protect crops."))
        elif r["tmin"] <= 5:
            alerts.append(("warning", f"{d}: cold night ({r['tmin']:.0f} C). Protect young plants."))
        if r["wind"] >= 40:
            alerts.append(("warning", f"{d}: strong wind ({r['wind']:.0f} km/h). Stake tall crops and do not spray."))
    return alerts


# ---------------------------------------------------------------- soil health
def soil_health(r: dict) -> tuple[int, list[str]]:
    """Score a soil / sensor reading from 0 to 100 and list issues."""
    score = 100
    issues: list[str] = []

    ph = r["ph"]
    if 6.0 <= ph <= 7.5:
        pass
    elif 5.5 <= ph < 6.0 or 7.5 < ph <= 8.0:
        score -= 10
        issues.append(f"Soil pH {ph:.1f} is slightly outside the ideal 6.0-7.5 range.")
    else:
        score -= 25
        issues.append(f"Soil pH {ph:.1f} is far from ideal - correct with lime (acidic) or gypsum (alkaline).")

    m = r["soil_moisture"]
    if 25 <= m <= 45:
        pass
    elif 18 <= m < 25 or 45 < m <= 50:
        score -= 10
        issues.append(f"Soil moisture {m:.0f}% is borderline.")
    else:
        score -= 20
        issues.append(f"Soil moisture {m:.0f}% is poor - irrigate or improve drainage.")

    for key, name, low in (("N", "Nitrogen", 40), ("P", "Phosphorus", 25), ("K", "Potassium", 30)):
        if r[key] < low:
            score -= 12
            issues.append(f"{name} is low ({r[key]:.0f}); plan a fertilizer dose.")
    return max(score, 0), issues
