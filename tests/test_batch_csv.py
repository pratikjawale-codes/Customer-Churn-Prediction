from __future__ import annotations

import importlib
import io

from data.generate_data import generate_telecom_churn_data

app_module = importlib.import_module("src.app")


def test_predict_csv_missing_file_returns_400(monkeypatch):
    monkeypatch.setattr(app_module, "model", object())
    monkeypatch.setattr(app_module, "preprocessor", object())
    resp = app_module.app.test_client().post("/predict-csv", data={})
    assert resp.status_code == 400


def test_predict_csv_scores_uploaded_customers(tmp_path, monkeypatch):
    from src.train import train_and_evaluate_models

    df = generate_telecom_churn_data(n_samples=150, seed=42)
    data_path = tmp_path / "train.csv"
    art_dir = tmp_path / "artifacts"
    df.to_csv(data_path, index=False)

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"file:///{(tmp_path / 'mlruns').as_posix()}")
    train_and_evaluate_models(str(data_path), str(art_dir))

    monkeypatch.setattr(app_module, "artifacts_dir", str(art_dir))
    monkeypatch.setattr(app_module, "model_path", str(art_dir / "best_model.pkl"))
    monkeypatch.setattr(app_module, "preprocessor_path", str(art_dir / "preprocessor.pkl"))
    app_module.load_artifacts()

    csv_bytes = io.BytesIO(df.drop(columns=["Churn"]).head(5).to_csv(index=False).encode("utf-8"))
    resp = app_module.app.test_client().post(
        "/predict-csv",
        data={"file": (csv_bytes, "customers.csv")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["predictions_count"] == 5
    assert "top_risk_factors" in payload["predictions"][0]
