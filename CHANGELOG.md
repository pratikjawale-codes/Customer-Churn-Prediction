# Changelog & Release Notes

All notable changes to **Pearl — Telecom Customer Churn Intelligence** are documented in this file.

## [1.0.0] - 2026-12-03

### Added
- **Per-Customer Explainability (`src/explainability.py`)**: Added global feature importance extraction (`extract_top_features`), per-customer risk driver explanations (`explain_customer_risk`), and tailored retention strategies (`get_retention_strategy`).
- **Derived Features**: Added `avg_monthly_spend`, `has_long_term_contract`, and `is_auto_pay` with strict non-negative bounds validation.
- **Model Telemetry & Batch CSV API**: Added `GET /metrics`, `POST /predict-csv`, `GET /favicon.ico`, and `AUTO_BOOTSTRAP_ARTIFACTS` startup fallback in `src/app.py`.
- **Dashboard Upgrades**: Added Model Benchmarks & Top Drivers panel, Risk Driver pills, Batch CSV Upload & Export, and Author attribution in Pearl UI.
- **CLI Options**: Added `--samples`, `--artifacts-dir`, and `--json` flags to `run_pipeline.py`.
- **Clean Repo & Free Deployment**: Added `render.yaml`, `Procfile`, `.github/workflows/ci.yml`, `.env.example`, `CHANGELOG.md`, `docs/`, `CONTRIBUTING.md`, and `SECURITY.md`.

### Fixed
- Disabled CatBoost `catboost_info/` file writing (`allow_writing_files=False`) and configured MLflow 3.x SQLite tracking inside `artifacts/mlflow.db` so no temporary DB/log files pollute the repo root.
- Removed stale untracked `catboost_info/`, `mlflow.db`, and `.egg-info/` clutter.

## [0.1.0] - Initial Release
- Synthetic telecom churn generator, 5-model training pipeline, Flask API, and Pearl web interface.
