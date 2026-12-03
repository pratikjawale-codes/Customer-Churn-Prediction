<div align="center">

# 🦪 Pearl — Telecom Customer Churn Intelligence

**Leak-Free 5-Model Churn Pipeline, Per-Customer Explainability &amp; Batch CSV Studio**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.0%2B-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-527661?style=for-the-badge)](LICENSE)

*Generate reproducible telecom customer profiles, benchmark 5 ML models with MLflow tracking, inspect per-customer risk drivers, and serve real-time &amp; batch CSV predictions through a Pearl-inspired web UI.*

</div>

---

> **Data note:** `data/generate_data.py` creates synthetic telecom records and churn labels for portfolio and engineering demonstration. Predictions and retention offers are not evidence of production billing accuracy.

---

## ✨ Key Features

- **Leak-Free 60/20/20 Split**: Splits into train, validation, and untouched test sets *before* fitting preprocessing.
- **5-Model Benchmark + Tuning**: Compares **Logistic Regression**, **Random Forest** (`GridSearchCV`), **XGBoost** (`GridSearchCV`), **LightGBM**, and **CatBoost** with MLflow tracking (`artifacts/mlruns`).
- **Engineered Domain Features**: Computes `tenure_group`, `charge_per_month_ratio`, `avg_monthly_spend`, `total_services_count`, `has_long_term_contract`, and `is_auto_pay`.
- **Explainability & Tailored Retention**: Returns global feature importances (`GET /metrics`), per-customer `top_risk_factors`, and profile-aware retention offers.
- **Batch CSV Scoring**: Upload a CSV via the UI or `POST /predict-csv` and download scored predictions.
- **Free-Tier Ready**: Includes `gunicorn`, `waitress`, `Dockerfile`, `Procfile`, and `render.yaml`.

---

## 🚀 Quick Start

```powershell
uv sync --extra test
uv run python run_pipeline.py
uv run python src/app.py
```

Open **`http://127.0.0.1:5000`**.

### Run Tests

```powershell
uv run pytest -v
```

---

## 🌐 REST API

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/health` | `GET` | Model readiness check |
| `/metrics` | `GET` | Validation benchmarks, test metrics &amp; top global features |
| `/predict` | `POST` | Single or batch JSON customer churn scoring |
| `/predict-csv` | `POST` | Multipart CSV upload scoring (up to 500 rows) |

---

## 📚 Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Leak-free ML &amp; serving flow
- [docs/FEATURE_ENGINEERING.md](docs/FEATURE_ENGINEERING.md) — Derived features &amp; validation rules
- [docs/MLFLOW_TRACKING.md](docs/MLFLOW_TRACKING.md) — MLflow SQLite tracking &amp; UI
- [docs/RETENTION_PLAYBOOK.md](docs/RETENTION_PLAYBOOK.md) — Risk bands &amp; retention actions
- [docs/API.md](docs/API.md) — REST endpoint reference &amp; examples
- [docs/MODEL_CARD.md](docs/MODEL_CARD.md) — Model families &amp; data notice
- [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) — Free-tier deployment on Render &amp; Hugging Face Spaces
- [docs/TESTING.md](docs/TESTING.md) &amp; [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md)
- [CHANGELOG.md](CHANGELOG.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md)

---

## 👤 Author

**Pratik Jawale**  
GitHub: [@pratikjawale-codes](https://github.com/pratikjawale-codes) · Email: [psjawale79@gmail.com](mailto:psjawale79@gmail.com)

Licensed under the [MIT License](LICENSE).
