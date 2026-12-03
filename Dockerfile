FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY . /app

# Train once while building the image so each container starts quickly.
RUN python run_pipeline.py \
    && rm -f data/telecom_churn_data.csv

EXPOSE 7860

CMD ["sh", "-c", "gunicorn src.app:app --bind 0.0.0.0:${PORT:-7860} --workers 2 --threads 2 --timeout 60"]
