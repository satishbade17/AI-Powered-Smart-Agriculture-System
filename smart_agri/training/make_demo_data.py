"""Generate synthetic demo datasets so the project runs without downloads.
For the final submission, replace them with the real Kaggle datasets
(Crop_recommendation.csv, crop_yield.csv) using the SAME column names."""
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
rng = np.random.default_rng(42)

# crop: (N, P, K, temp, humidity, ph, rainfall) means
CROPS = {
    "rice": (80, 48, 40, 24, 82, 6.4, 230), "wheat": (100, 50, 40, 18, 60, 6.8, 80),
    "maize": (78, 48, 20, 23, 65, 6.2, 85), "cotton": (118, 46, 20, 24, 80, 6.9, 80),
    "chickpea": (40, 68, 80, 19, 17, 7.3, 80), "banana": (100, 82, 50, 27, 80, 6.0, 105),
    "mango": (20, 28, 30, 31, 50, 5.7, 95), "grapes": (23, 132, 200, 24, 82, 6.0, 70),
    "coffee": (101, 28, 30, 25, 58, 6.8, 158), "jute": (78, 46, 40, 25, 80, 6.7, 175),
}


def crop_data(n_per=200):
    rows = []
    sd = (12, 8, 8, 2.5, 6, .4, 25)
    for crop, mu in CROPS.items():
        x = rng.normal(mu, sd, size=(n_per, 7))
        x[:, 5] = x[:, 5].clip(4.5, 9)
        x = np.clip(x, 0, None)
        df = pd.DataFrame(x, columns=["N", "P", "K", "temperature", "humidity", "ph", "rainfall"])
        df["label"] = crop
        rows.append(df)
    out = pd.concat(rows).sample(frac=1, random_state=1).round(2)
    out.to_csv(DATA / "Crop_recommendation.csv", index=False)
    print("crop rows:", len(out))


def yield_data(n=3000):
    states = ["Maharashtra", "Punjab", "Uttar Pradesh", "Karnataka", "Gujarat", "Tamil Nadu"]
    crops = ["Rice", "Wheat", "Maize", "Cotton", "Sugarcane", "Soybean"]
    seasons = ["Kharif", "Rabi", "Whole Year"]
    base = {"Rice": 2.5, "Wheat": 3.0, "Maize": 2.8, "Cotton": .5, "Sugarcane": 70, "Soybean": 1.1}
    d = pd.DataFrame({
        "State": rng.choice(states, n), "Crop": rng.choice(crops, n), "Season": rng.choice(seasons, n),
        "Area": rng.uniform(1, 500, n), "Annual_Rainfall": rng.uniform(400, 2000, n),
        "Fertilizer": rng.uniform(50, 250, n), "Pesticide": rng.uniform(0.1, 3, n)})
    d["Yield"] = d.Crop.map(base) * (1 + .0003 * d.Annual_Rainfall.clip(upper=1200)
                                     + .002 * d.Fertilizer) * rng.normal(1, .08, n)
    d.round(2).to_csv(DATA / "crop_yield.csv", index=False)
    print("yield rows:", len(d))


def price_data(days=730):
    t = pd.date_range(end=pd.Timestamp.today().normalize(), periods=days)
    p = 2200 + 400 * np.sin(np.arange(days) / 365 * 2 * np.pi) + np.arange(days) * .4 + rng.normal(0, 40, days)
    pd.DataFrame({"date": t, "price": p.round(0)}).to_csv(DATA / "market_prices.csv", index=False)
    print("price rows:", days)


if __name__ == "__main__":
    crop_data(); yield_data(); price_data()
