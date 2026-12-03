from __future__ import annotations

import importlib

from data.generate_data import generate_telecom_churn_data
from src.train import train_and_evaluate_models

app_module = importlib.import_module("src.app")


def test_single_dict_predict_assigns_default_customer_id(tmp_path, monkeypatch):
    df = generate_telecom_churn_data(n_samples=150, seed=9)
    data_path = tmp_path / "d.csv"
    art_dir = tmp_path / "art"
    df.to_csv(data_path, index=False)
    train_and_evaluate_models(str(data_path), str(art_dir))

    monkeypatch.setattr(app_module, "artifacts_dir", str(art_dir))
    monkeypatch.setattr(app_module, "model_path", str(art_dir / "best_model.pkl"))
    monkeypatch.setattr(app_module, "preprocessor_path", str(art_dir / "preprocessor.pkl"))
    app_module.load_artifacts()

    record = df.drop(columns=["Churn", "customerID"]).iloc[0].to_dict()
    resp = app_module.app.test_client().post("/predict", json=record)
    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["predictions_count"] == 1
    assert payload["predictions"][0]["customerID"] == "CUST-REQ-1"
