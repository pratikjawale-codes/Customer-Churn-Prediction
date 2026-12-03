# Testing Guide

Run the full test suite:

```bash
python -m pytest -v
```

## Test Coverage
- `tests/test_pipeline.py` — Data generation, preprocessing, model training, `/health`, and `/predict`
- `tests/test_preprocessing_edge_cases.py` — Negative numeric validation and derived features
- `tests/test_explainability.py` — Feature importances, per-customer risk drivers, and retention offers
- `tests/test_api_metrics.py` & `tests/test_api_validation.py` — `/metrics`, `/favicon.ico`, and payload guards
- `tests/test_batch_csv.py` — `/predict-csv` multipart CSV batch scoring
- `tests/test_cli_pipeline.py`, `tests/test_config.py`, `tests/test_data_generator.py`
