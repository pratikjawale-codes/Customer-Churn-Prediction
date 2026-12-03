# Troubleshooting

## 1. `/health` returns `uninitialized`
- Run `python run_pipeline.py` to generate `artifacts/best_model.pkl`, `artifacts/preprocessor.pkl`, and `artifacts/model_metrics.json`.

## 2. `uv` Trampoline Error on Windows
- Recreate `.venv` using `uv sync --extra test` on Python 3.12+.

## 3. `/predict-csv` returns `400`
- Verify the CSV contains all 19 required customer columns (`src/config.py`).
