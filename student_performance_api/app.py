from pathlib import Path
import joblib
import pandas as pd
from flask import Flask, jsonify, request

BASE_DIR = Path(__file__).resolve().parent
bundle = joblib.load(BASE_DIR / "student_model.joblib")
model = bundle["model"]
FEATURES = bundle["features"]

app = Flask(__name__)

@app.get("/")
def home():
    return jsonify({
        "message": "Student Performance Prediction API",
        "prediction_route": "POST /predict",
        "required_features": FEATURES
    })

@app.get("/health")
def health():
    return jsonify({"status": "ok"})

@app.post("/predict")
def predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Send a JSON object in the request body."}), 400

    missing = [feature for feature in FEATURES if feature not in payload]
    if missing:
        return jsonify({"error": "Missing required features.", "missing": missing}), 400

    try:
        row = {feature: float(payload[feature]) for feature in FEATURES}
    except (TypeError, ValueError):
        return jsonify({"error": "All feature values must be numeric."}), 400

    X = pd.DataFrame([row], columns=FEATURES)
    prediction = float(model.predict(X)[0])
    return jsonify({"predicted_final_score": round(prediction, 2)})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
