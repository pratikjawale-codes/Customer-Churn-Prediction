import json
import logging
import os
import sys

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request
from waitress import serve

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(base_dir)
from src.config import (
    ARTIFACTS_DIR,
    AUTO_BOOTSTRAP_ARTIFACTS,
    DATA_DIR,
    HOST,
    PORT,
    REQUIRED_CUSTOMER_COLUMNS,
)
from src.data_processing import ChurnDataPreprocessor
from src.explainability import explain_customer_risk, get_retention_strategy

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("churn_api")

app = Flask(__name__)

artifacts_dir = str(ARTIFACTS_DIR)
model_path = os.path.join(artifacts_dir, "best_model.pkl")
preprocessor_path = os.path.join(artifacts_dir, "preprocessor.pkl")

model = None
preprocessor = None


def load_artifacts():
    global model, preprocessor
    if os.path.exists(model_path) and os.path.exists(preprocessor_path):
        model = joblib.load(model_path)
        preprocessor = ChurnDataPreprocessor.load(preprocessor_path)
        logger.info("Loaded model and preprocessor from %s", artifacts_dir)
    elif AUTO_BOOTSTRAP_ARTIFACTS:
        logger.info("Auto-bootstrapping synthetic dataset and model artifacts in %s", artifacts_dir)
        from data.generate_data import generate_telecom_churn_data
        from src.train import train_and_evaluate_models

        os.makedirs(DATA_DIR, exist_ok=True)
        data_file = os.path.join(str(DATA_DIR), "telecom_churn_data.csv")
        if not os.path.exists(data_file):
            generate_telecom_churn_data(n_samples=1000).to_csv(data_file, index=False)
        train_and_evaluate_models(data_file, artifacts_dir)
        model = joblib.load(model_path)
        preprocessor = ChurnDataPreprocessor.load(preprocessor_path)
    else:
        logger.warning("Model or preprocessor artifacts not found in %s", artifacts_dir)


@app.before_request
def initialize():
    if model is None or preprocessor is None:
        load_artifacts()


@app.route("/health", methods=["GET"])
def health():
    status = "healthy" if (model is not None and preprocessor is not None) else "uninitialized"
    return jsonify(
        {
            "status": status,
            "service": "AI-Based Telecom Customer Churn Prediction API",
            "version": "1.0.0",
        }
    )


@app.route("/favicon.ico", methods=["GET"])
def favicon():
    return ("", 204)


@app.route("/metrics", methods=["GET"])
def metrics():
    metrics_file = os.path.join(artifacts_dir, "model_metrics.json")
    if not os.path.exists(metrics_file):
        return jsonify({"error": "Model metrics not found. Run training pipeline first."}), 404
    with open(metrics_file, "r", encoding="utf-8") as f:
        return jsonify(json.load(f))


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


def _score_records(data: list[dict]) -> list[dict]:
    input_df = pd.DataFrame(data)
    X_transformed = preprocessor.transform(input_df)
    predictions = model.predict(X_transformed)
    probabilities = model.predict_proba(X_transformed)[:, 1]

    results = []
    for i, (pred, proba) in enumerate(zip(predictions, probabilities)):
        prob_val = float(proba)
        risk_level = (
            "High Risk"
            if prob_val > 0.65
            else ("Medium Risk" if prob_val > 0.40 else "Low Risk")
        )
        record = data[i]
        cust_id = record.get("customerID") or f"CUST-REQ-{i + 1}"
        results.append(
            {
                "customerID": cust_id,
                "churn_prediction": "Yes" if pred == 1 else "No",
                "churn_probability": round(prob_val, 4),
                "risk_level": risk_level,
                "top_risk_factors": explain_customer_risk(record, prob_val),
                "recommended_action": get_retention_strategy(risk_level, record),
            }
        )
    return results


@app.route("/predict", methods=["POST"])
def predict():
    if model is None or preprocessor is None:
        load_artifacts()
        if model is None or preprocessor is None:
            return jsonify({"error": "Model artifacts not loaded. Train the model first."}), 500

    data = request.get_json(silent=True)
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list) or not data:
        return jsonify({"error": "Provide one customer object or a non-empty list."}), 400
    if any(not isinstance(record, dict) for record in data):
        return jsonify({"error": "Every prediction input must be a customer object."}), 400

    required_columns = set(REQUIRED_CUSTOMER_COLUMNS)
    missing_by_record = [sorted(required_columns - record.keys()) for record in data]
    if any(missing_by_record):
        return (
            jsonify(
                {
                    "error": "Each customer must include all required fields.",
                    "missing_fields": sorted(set().union(*map(set, missing_by_record))),
                }
            ),
            400,
        )

    try:
        results = _score_records(data)
    except (TypeError, ValueError) as error:
        return jsonify({"error": f"Invalid customer input: {error}"}), 400

    return jsonify(
        {
            "status": "success",
            "predictions_count": len(results),
            "predictions": results,
        }
    )


@app.route("/predict-csv", methods=["POST"])
def predict_csv():
    if model is None or preprocessor is None:
        load_artifacts()
        if model is None or preprocessor is None:
            return jsonify({"error": "Model artifacts not loaded. Train the model first."}), 500

    if "file" not in request.files:
        return jsonify({"error": "Upload a CSV file under form field 'file'."}), 400

    try:
        df = pd.read_csv(request.files["file"]).head(500)
    except Exception as exc:
        return jsonify({"error": f"Could not parse CSV: {exc}"}), 400

    if df.empty:
        return jsonify({"error": "Uploaded CSV has no rows."}), 400

    missing = sorted(set(REQUIRED_CUSTOMER_COLUMNS) - set(df.columns))
    if missing:
        return jsonify({"error": "CSV missing required columns.", "missing_fields": missing}), 400

    try:
        results = _score_records(df.to_dict(orient="records"))
    except (TypeError, ValueError) as error:
        return jsonify({"error": f"Invalid CSV data: {error}"}), 400

    return jsonify(
        {
            "status": "success",
            "predictions_count": len(results),
            "predictions": results,
        }
    )


if __name__ == "__main__":
    load_artifacts()
    serve(app, host=HOST, port=PORT)
