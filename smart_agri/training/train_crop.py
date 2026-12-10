"""Train and compare models for crop recommendation. Saves the best to models/crop_model.pkl"""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data" / "Crop_recommendation.csv")
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
X, y = df[FEATURES], df["label"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=42)

models = {
    "RandomForest": RandomForestClassifier(n_estimators=300, random_state=42),
    "GradientBoosting": GradientBoostingClassifier(random_state=42),
    "SVM": make_pipeline(StandardScaler(), SVC(probability=True)),
    "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier()),
}
results, best, best_f1 = [], None, -1
for name, m in models.items():
    cv = cross_val_score(m, Xtr, ytr, cv=5).mean()
    m.fit(Xtr, ytr)
    pred = m.predict(Xte)
    acc, f1 = accuracy_score(yte, pred), f1_score(yte, pred, average="macro")
    results.append({"model": name, "cv_acc": round(cv, 4), "test_acc": round(acc, 4), "macro_f1": round(f1, 4)})
    if f1 > best_f1:
        best, best_f1, best_name = m, f1, name

res = pd.DataFrame(results)
print(res.to_string(index=False))
print(f"\nBest: {best_name}\n", classification_report(yte, best.predict(Xte)))
(ROOT / "models").mkdir(exist_ok=True)
joblib.dump({"model": best, "features": FEATURES}, ROOT / "models" / "crop_model.pkl")
res.to_csv(ROOT / "models" / "crop_model_comparison.csv", index=False)
print("saved models/crop_model.pkl")
