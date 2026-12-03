from __future__ import annotations

import importlib
import json

app_module = importlib.import_module("src.app")


def test_favicon_returns_204():
    resp = app_module.app.test_client().get("/favicon.ico")
    assert resp.status_code == 204


def test_metrics_returns_404_when_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "artifacts_dir", str(tmp_path))
    resp = app_module.app.test_client().get("/metrics")
    assert resp.status_code == 404


def test_metrics_returns_json_when_present(monkeypatch, tmp_path):
    (tmp_path / "model_metrics.json").write_text(
        json.dumps({"best_model": "XGBoost", "test_metrics": {"roc_auc": 0.85}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(app_module, "artifacts_dir", str(tmp_path))
    resp = app_module.app.test_client().get("/metrics")
    assert resp.status_code == 200
    assert resp.get_json()["best_model"] == "XGBoost"
