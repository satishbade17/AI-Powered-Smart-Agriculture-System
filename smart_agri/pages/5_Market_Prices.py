import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from utils.ui import setup_page, hero, card, ROOT

# statsmodels is optional: without it the page uses a simple trend + weekly-season fallback
try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    HAS_SM = True
except ImportError:
    HAS_SM = False

setup_page("Market Prices", "💹")
hero("💹 Market Price Forecast", "Holt-Winters time-series forecast. Upload Agmarknet data (date, price) or use the demo series.")

up = st.file_uploader("CSV with columns: date, price (Rs/quintal)", type="csv")
path = ROOT / "data" / "market_prices.csv"
if up:
    df = pd.read_csv(up)
elif path.exists():
    df = pd.read_csv(path)
else:
    st.warning("Run `python training/make_demo_data.py` or upload a CSV.")
    st.stop()

df["date"] = pd.to_datetime(df["date"])
s = df.set_index("date")["price"].asfreq("D").interpolate()
horizon = st.slider("Forecast days", 7, 90, 30)


def fallback_forecast(series: pd.Series, h: int) -> pd.Series:
    """Linear trend on the last 90 days plus an average weekly pattern."""
    tail = series.values[-90:]
    t = np.arange(len(tail))
    slope, intercept = np.polyfit(t, tail, 1)
    resid = tail - (intercept + slope * t)
    season = np.array([resid[i::7].mean() for i in range(7)])
    ft = np.arange(len(tail), len(tail) + h)
    vals = intercept + slope * ft + season[ft % 7]
    idx = pd.date_range(series.index[-1] + pd.Timedelta(days=1), periods=h, freq="D")
    return pd.Series(vals, index=idx)


if HAS_SM:
    model = ExponentialSmoothing(s, trend="add", seasonal="add", seasonal_periods=7).fit()
    fc = model.forecast(horizon)
else:
    st.info("statsmodels is not installed, so a simple trend + weekly-season forecast is shown. "
            "Run `pip install statsmodels` to use Holt-Winters.")
    fc = fallback_forecast(s, horizon)

fig = go.Figure()
fig.add_scatter(x=s.index[-180:], y=s.values[-180:], name="History")
fig.add_scatter(x=fc.index, y=fc.values, name="Forecast", line=dict(dash="dash", color="#e53935"))
fig.update_layout(title="Price (Rs/quintal)", legend=dict(orientation="h"))
st.plotly_chart(fig, use_container_width=True)

best = fc.idxmax()
card("Selling suggestion", f"Highest forecast price <b>Rs {fc.max():.0f}</b> around <b>{best:%d %b %Y}</b>. "
                           f"Today's price: Rs {s.iloc[-1]:.0f}.")
