# MLflow Experiment Tracking

`src/train.py` logs all 5 candidate models (`Logistic Regression`, `Random Forest`, `XGBoost`, `LightGBM`, `CatBoost`) to an isolated SQLite tracking backend inside `artifacts/mlflow.db` (or `MLFLOW_TRACKING_URI` if set), keeping the repository root clean.

## Logged Artifacts & Metrics
- Best `GridSearchCV` hyperparameters for Random Forest & XGBoost
- Validation `accuracy`, `precision`, `recall`, `f1_score`, `roc_auc`

## View Locally
```powershell
uv run mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db
```
