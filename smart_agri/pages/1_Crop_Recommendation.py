from pathlib import Path
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
from utils.ui import setup_page, hero, card, need_model, ROOT
from utils.db import log

setup_page("Crop Recommendation", "🌱")
hero("🌱 Crop Recommendation", "Enter soil and climate values (or use the simulated sensor reading).")

MP = ROOT / "models" / "crop_model.pkl"
if not need_model(MP, "python training/make_demo_data.py\npython training/train_crop.py"):
    st.stop()


@st.cache_resource
def load_crop_model():
    return joblib.load(MP)


bundle = load_crop_model()
model, feats = bundle["model"], bundle["features"]

c1, c2 = st.columns(2)
with c1:
    N = st.slider("Nitrogen (N) kg/ha", 0, 140, 80)
    P = st.slider("Phosphorus (P) kg/ha", 5, 145, 48)
    K = st.slider("Potassium (K) kg/ha", 5, 205, 40)
    ph = st.slider("Soil pH", 3.5, 9.5, 6.5, .1)
with c2:
    temp = st.slider("Temperature °C", 8.0, 44.0, 25.0, .5)
    hum = st.slider("Humidity %", 14.0, 100.0, 70.0, .5)
    rain = st.slider("Rainfall mm", 20.0, 300.0, 120.0, 1.0)

if st.button("Recommend crop", type="primary"):
    x = pd.DataFrame([[N, P, K, temp, hum, ph, rain]], columns=feats)
    proba = model.predict_proba(x)[0]
    top = pd.DataFrame({"crop": model.classes_, "confidence": proba}).sort_values("confidence", ascending=False)
    best = top.iloc[0]
    card(f"✅ Best crop: {best.crop.title()}", f"Confidence <b>{best.confidence:.0%}</b>")
    st.plotly_chart(px.bar(top.head(5), x="confidence", y="crop", orientation="h",
                           title="Top 5 recommendations").update_yaxes(autorange="reversed"),
                    use_container_width=True)
    st.session_state["last_crop"] = best.crop
    st.session_state["report_crop"] = {"Recommended crop": best.crop.title(),
                                       "Confidence": f"{best.confidence:.0%}",
                                       "Inputs": f"N={N}, P={P}, K={K}, pH={ph}, T={temp}, H={hum}, Rain={rain}"}
    log("crop", dict(N=N, P=P, K=K, ph=ph, temp=temp, hum=hum, rain=rain), best.crop)

    # fertilizer hints
    tips = []
    if N < 50: tips.append("Nitrogen is low - apply urea in split doses or add compost/green manure.")
    if P < 30: tips.append("Phosphorus is low - apply DAP / SSP at sowing.")
    if K < 30: tips.append("Potassium is low - apply MOP (muriate of potash).")
    if ph < 5.5: tips.append("Soil is acidic - apply agricultural lime.")
    if ph > 8: tips.append("Soil is alkaline - apply gypsum and organic matter.")
    st.subheader("Fertilizer & soil advice")
    for t in tips or ["Nutrient levels look balanced for most crops."]:
        st.write("•", t)

cmp = ROOT / "models" / "crop_model_comparison.csv"
if cmp.exists():
    with st.expander("Model comparison (for report / viva)"):
        st.dataframe(pd.read_csv(cmp), use_container_width=True)
