"""Train crop-yield regression. Saves models/yield_model.pkl"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data" / "crop_yield.csv")
CAT, NUM = ["State", "Crop", "Season"], ["Area", "Annual_Rainfall", "Fertilizer", "Pesticide"]
X, y = df[CAT + NUM], df["Yield"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=42)

pipe = Pipeline([
    ("prep", ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CAT)], remainder="passthrough")),
    ("gbr", GradientBoostingRegressor(n_estimators=300, max_depth=4, learning_rate=.08, random_state=42)),
])
pipe.fit(Xtr, ytr)
p = pipe.predict(Xte)
print(f"R2={r2_score(yte, p):.3f}  MAE={mean_absolute_error(yte, p):.3f}  RMSE={np.sqrt(np.mean((yte-p)**2)):.3f}")
joblib.dump({"model": pipe, "cat": CAT, "num": NUM,
             "choices": {c: sorted(df[c].unique().tolist()) for c in CAT}}, ROOT / "models" / "yield_model.pkl")
print("saved models/yield_model.pkl")
