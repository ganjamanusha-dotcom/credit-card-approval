"""
app.py
------
Flask web application for the Credit Card Approval Prediction System.
Endpoints:
  GET  /           → serve index.html
  POST /predict    → run best model, return JSON result
  GET  /metrics    → return model performance metrics from results.json
  GET  /plots      → list available plot filenames
"""

import os
import sys
import json
import numpy as np
import joblib
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")

app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app)

# ── Load model & preprocessors ────────────────────────────────────────────────
def load_artifacts():
    model_path = os.path.join(MODELS_DIR, "best_model.pkl")
    if not os.path.exists(model_path):
        return None, None, None, None, None

    model          = joblib.load(model_path)
    scaler         = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    label_encoders = joblib.load(os.path.join(MODELS_DIR, "label_encoders.pkl"))
    feature_cols   = joblib.load(os.path.join(MODELS_DIR, "feature_cols.pkl"))

    best_name_path = os.path.join(MODELS_DIR, "best_model_name.txt")
    best_name = open(best_name_path).read().strip() if os.path.exists(best_name_path) else "Unknown"

    return model, scaler, label_encoders, feature_cols, best_name

model, scaler, label_encoders, feature_cols, best_model_name = load_artifacts()

CATEGORICAL_COLS = [
    "Gender", "Married", "BankCustomer", "EducationLevel",
    "Ethnicity", "PriorDefault", "Employed", "DriversLicense", "Citizen"
]
NUMERIC_COLS = ["Age", "Debt", "YearsEmployed", "CreditScore", "ZipCode", "Income"]


def preprocess_input(data: dict):
    """Transform raw form input into model-ready feature vector."""
    row = {}

    # Categorical: encode with saved label encoders
    for col in CATEGORICAL_COLS:
        val = str(data.get(col, ""))
        le  = label_encoders.get(col)
        if le is not None:
            try:
                row[col] = int(le.transform([val])[0])
            except ValueError:
                # Unseen label → use 0
                row[col] = 0
        else:
            row[col] = 0

    # Numeric: collect raw values
    numeric_values = []
    for col in NUMERIC_COLS:
        try:
            numeric_values.append(float(data.get(col, 0)))
        except (ValueError, TypeError):
            numeric_values.append(0.0)

    # Scale numeric
    scaled = scaler.transform([numeric_values])[0]
    for i, col in enumerate(NUMERIC_COLS):
        row[col] = scaled[i]

    # Build feature vector in training order
    features = [row[col] for col in feature_cols]
    return np.array(features).reshape(1, -1)


@app.route("/")
def index():
    return render_template("index.html", best_model=best_model_name)


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({
            "error": "Model not trained yet. Run: python src/evaluate_models.py"
        }), 503

    data = request.get_json(force=True)
    if not data:
        return jsonify({"error": "No input data provided"}), 400

    try:
        X = preprocess_input(data)
        prediction = int(model.predict(X)[0])
        proba      = model.predict_proba(X)[0]
        confidence = round(float(proba[prediction]) * 100, 1)

        return jsonify({
            "prediction":  prediction,
            "approved":    prediction == 1,
            "label":       "Approved ✓" if prediction == 1 else "Rejected ✗",
            "confidence":  confidence,
            "model_used":  best_model_name
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/metrics")
def metrics():
    results_path = os.path.join(MODELS_DIR, "results.json")
    if not os.path.exists(results_path):
        return jsonify({"error": "No results found. Train models first."}), 404
    with open(results_path) as f:
        results = json.load(f)
    return jsonify(results)


@app.route("/plots")
def plots():
    plots_dir = os.path.join(app.static_folder, "plots")
    if not os.path.exists(plots_dir):
        return jsonify([])
    files = [f for f in os.listdir(plots_dir) if f.endswith(".png")]
    return jsonify(files)


if __name__ == "__main__":
    if model is None:
        print("\n[WARNING] No trained model found.")
        print("  Run first: python src/evaluate_models.py\n")
    else:
        print(f"\n[INFO] Loaded model: {best_model_name}")
    print("[INFO] Starting Flask server at http://localhost:5000\n")
    app.run(debug=True, host="0.0.0.0", port=5000)
