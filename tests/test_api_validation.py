from __future__ import annotations

import importlib

app_module = importlib.import_module("src.app")


def test_predict_rejects_empty_and_non_dict_payloads(monkeypatch):
    monkeypatch.setattr(app_module, "model", object())
    monkeypatch.setattr(app_module, "preprocessor", object())
    client = app_module.app.test_client()

    empty_list = client.post("/predict", json=[])
    assert empty_list.status_code == 400

    bad_item = client.post("/predict", json=["not-a-dict"])
    assert bad_item.status_code == 400
