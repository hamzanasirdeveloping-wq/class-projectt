from pathlib import Path
import json
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent
# Put your existing CSV beside this script. It may be named either way.
CANDIDATES = [BASE_DIR / "student_report_detailed.csv", BASE_DIR / "student_report.csv"]
CSV_PATH = next((p for p in CANDIDATES if p.exists()), None)
if CSV_PATH is None:
    raise FileNotFoundError("Place student_report_detailed.csv or student_report.csv beside train_model.py")

TARGET = "final_Score"
FEATURES = ["study_hour", "age", "Medu", "Fedu", "studytime",
            "failures", "absences", "G1", "G2"]

df = pd.read_csv(CSV_PATH)
missing = [c for c in [TARGET, *FEATURES] if c not in df.columns]
if missing:
    raise ValueError(
        f"CSV is missing columns: {missing}. Use the detailed CSV with these columns."
    )

# Keep only rows with a known target; missing feature values are imputed.
data = df[[*FEATURES, TARGET]].copy()
data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")
for col in FEATURES:
    data[col] = pd.to_numeric(data[col], errors="coerce")
data = data.dropna(subset=[TARGET])

if len(data) < 2:
    raise ValueError("At least 2 rows with a known final_Score are required to train.")

X = data[FEATURES]
y = data[TARGET]

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("regressor", RandomForestRegressor(
        n_estimators=200, random_state=42, min_samples_leaf=1
    ))
])
model.fit(X, y)

joblib.dump({"model": model, "features": FEATURES}, BASE_DIR / "student_model.joblib")
(BASE_DIR / "model_info.json").write_text(
    json.dumps({"target": TARGET, "features": FEATURES, "training_rows": len(data)}, indent=2),
    encoding="utf-8"
)

# SHAP values for the fitted Random Forest.
imputed_X = model.named_steps["imputer"].transform(X)
explainer = shap.TreeExplainer(model.named_steps["regressor"])
shap_values = explainer.shap_values(imputed_X)

plt.figure()
shap.summary_plot(shap_values, imputed_X, feature_names=FEATURES, show=False)
plt.tight_layout()
plt.savefig(BASE_DIR / "shap_summary.png", dpi=180, bbox_inches="tight")
plt.close()

# Mean absolute SHAP values give a global feature-importance ranking.
importances = abs(shap_values).mean(axis=0)
ranking = sorted(zip(FEATURES, importances), key=lambda item: item[1], reverse=True)
print(f"Trained using {len(data)} rows from {CSV_PATH.name}")
print("Top 3 features (mean absolute SHAP value):")
for name, value in ranking[:3]:
    print(f"- {name}: {value:.4f}")
print("Saved student_model.joblib, model_info.json, and shap_summary.png")
