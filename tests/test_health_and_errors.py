from __future__ import annotations

import importlib

app_module = importlib.import_module("src.app")


def test_predict_returns_500_when_artifacts_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, "model", None)
    monkeypatch.setattr(app_module, "preprocessor", None)
    monkeypatch.setattr(app_module, "AUTO_BOOTSTRAP_ARTIFACTS", False)
    monkeypatch.setattr(app_module, "model_path", str(tmp_path / "missing_m.pkl"))
    monkeypatch.setattr(app_module, "preprocessor_path", str(tmp_path / "missing_p.pkl"))

    resp = app_module.app.test_client().post("/predict", json={"tenure": 12})
    assert resp.status_code == 500
    assert "not loaded" in resp.get_json()["error"]
