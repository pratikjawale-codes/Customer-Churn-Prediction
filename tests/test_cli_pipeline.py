from __future__ import annotations

import json

import run_pipeline


def test_run_pipeline_cli_json(tmp_path, monkeypatch, capsys):
    art_dir = tmp_path / "artifacts"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"file:///{(tmp_path / 'mlruns').as_posix()}")
    rc = run_pipeline.main(["--samples", "150", "--artifacts-dir", str(art_dir), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert "best_model" in payload
    assert "test_metrics" in payload
    assert (art_dir / "model_metrics.json").exists()
