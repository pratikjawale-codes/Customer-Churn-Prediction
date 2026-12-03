from __future__ import annotations

import importlib

import src.config as cfg


def test_config_env_overrides(monkeypatch):
    monkeypatch.setenv("AUTO_BOOTSTRAP_ARTIFACTS", "true")
    monkeypatch.setenv("PORT", "7860")
    reloaded = importlib.reload(cfg)
    assert reloaded.AUTO_BOOTSTRAP_ARTIFACTS is True
    assert reloaded.PORT == 7860
