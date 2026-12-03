# Architecture Overview

## 1. End-to-End ML & Serving Pipeline

```text
Synthetic Telecom Generator (data/generate_data.py)
  │
  ▼
Leak-Free 60 / 20 / 20 Stratified Split (Train / Validation / Untouched Test)
  │
  ▼
ChurnDataPreprocessor (src/data_processing.py)
  • Bounds validation (tenure >= 0, MonthlyCharges >= 0, TotalCharges >= 0)
  • Engineered features: tenure_group, charge_per_month_ratio, avg_monthly_spend,
    total_services_count, has_long_term_contract, is_auto_pay
  • Median imputation + StandardScaler (numeric) & Mode + OneHotEncoder (categorical)
  │
  ▼
5-Model Selection & Tuning (src/train.py)
  • Logistic Regression, Random Forest (GridSearchCV), XGBoost (GridSearchCV),
    LightGBM, CatBoost (allow_writing_files=False)
  • Selected by Validation ROC-AUC, refit on Train+Val, evaluated once on Test
  │
  ▼
Serving & Explainability (src/app.py + src/explainability.py)
  • /, /health, /metrics, /predict, /predict-csv
```
