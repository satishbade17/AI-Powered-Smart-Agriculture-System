import joblib
import pandas as pd
import streamlit as st
from utils.ui import setup_page, hero, card, need_model, ROOT
from utils.db import log

setup_page("Yield Prediction", "📈")
hero("📈 Yield Prediction", "Estimate expected yield (tonnes/hectare) from crop, season and inputs.")

MP = ROOT / "models" / "yield_model.pkl"
if not need_model(MP, "python training/make_demo_data.py\npython training/train_yield.py"):
    st.stop()


@st.cache_resource
def load_yield_model():
    return joblib.load(MP)


b = load_yield_model()
ch = b["choices"]
c1, c2 = st.columns(2)
with c1:
    state = st.selectbox("State", ch["State"])
    crop = st.selectbox("Crop", ch["Crop"])
    season = st.selectbox("Season", ch["Season"])
with c2:
    area = st.number_input("Area (hectares)", 0.5, 5000.0, 10.0)
    rain = st.number_input("Annual rainfall (mm)", 100.0, 4000.0, 900.0)
    fert = st.number_input("Fertilizer (kg/ha)", 0.0, 500.0, 120.0)
    pest = st.number_input("Pesticide (kg/ha)", 0.0, 10.0, 1.0)

if st.button("Predict yield", type="primary"):
    X = pd.DataFrame([[state, crop, season, area, rain, fert, pest]], columns=b["cat"] + b["num"])
    y = float(b["model"].predict(X)[0])
    card("Expected yield", f"<b>{y:.2f}</b> t/ha &nbsp;·&nbsp; total ≈ <b>{y * area:.1f}</b> tonnes on {area} ha")
    st.session_state["report_yield"] = {"Crop": crop, "State": state, "Yield (t/ha)": f"{y:.2f}",
                                        "Total (tonnes)": f"{y * area:.1f}"}
    log("yield", dict(state=state, crop=crop, season=season, area=area), f"{y:.2f} t/ha")
    sens = pd.DataFrame({"Fertilizer kg/ha": [fert * f for f in (.5, .75, 1, 1.25, 1.5)]})
    sens["Predicted yield"] = [float(b["model"].predict(pd.DataFrame([[state, crop, season, area, rain, f, pest]],
                                      columns=b["cat"] + b["num"]))[0]) for f in sens["Fertilizer kg/ha"]]
    st.subheader("What-if: change fertilizer")
    st.line_chart(sens, x="Fertilizer kg/ha", y="Predicted yield")
