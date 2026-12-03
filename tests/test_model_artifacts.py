from __future__ import annotations

import json

from data.generate_data import generate_telecom_churn_data
from src.train import train_and_evaluate_models


def test_model_metrics_json_contains_expected_sections(tmp_path):
    df = generate_telecom_churn_data(n_samples=150, seed=11)
    data_path = tmp_path / "data.csv"
    art_dir = tmp_path / "artifacts"
    df.to_csv(data_path, index=False)

    train_and_evaluate_models(str(data_path), str(art_dir))
    metrics = json.loads((art_dir / "model_metrics.json").read_text(encoding="utf-8"))

    assert "best_model" in metrics
    assert "dataset_summary" in metrics
    assert metrics["dataset_summary"]["total_rows"] <= 150
    assert "validation_results" in metrics
    assert "test_metrics" in metrics
    assert "top_features" in metrics
    assert len(metrics["top_features"]) > 0
