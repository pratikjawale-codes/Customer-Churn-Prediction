# Free-Tier Deployment Guide ($0)

## 1. Render (Free Web Service)
1. Connect `pratikjawale-codes/Customer-Churn-Prediction` on [render.com](https://render.com) using [`render.yaml`](../render.yaml).
2. `render.yaml` runs `python run_pipeline.py` during build and starts `gunicorn src.app:app` on `$PORT`.

## 2. Hugging Face Spaces (Docker SDK)
1. Create a **Docker** Space and push this repository.
2. [`Dockerfile`](../Dockerfile) trains the synthetic-data pipeline during build and serves `src.app:app` on `${PORT:-7860}`.
