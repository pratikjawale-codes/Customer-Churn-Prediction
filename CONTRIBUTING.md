# Contributing to Pearl — Customer Churn Intelligence

## Setup
```powershell
uv sync --extra test
uv run pytest -v
```

## Guidelines
- Keep training and preprocessing strictly leak-free (fit only on train, evaluate once on test).
- Never commit `artifacts/`, `catboost_info/`, or `mlflow.db` to git.
- Run `pytest -v` before opening a pull request.
