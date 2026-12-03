# REST API Reference

## Endpoints

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/` | `GET` | Serves the Pearl Customer Churn Intelligence web UI |
| `/health` | `GET` | Returns `{"status": "healthy" | "uninitialized", "service": ..., "version": "1.0.0"}` |
| `/metrics` | `GET` | Returns `artifacts/model_metrics.json` (validation results, test metrics, top features) |
| `/predict` | `POST` | Scores one customer JSON object or a non-empty list of customer objects |
| `/predict-csv` | `POST` | Multipart CSV upload (`file` field, up to 500 rows) |

## Example `POST /predict` Response

```json
{
  "status": "success",
  "predictions_count": 1,
  "predictions": [
    {
      "customerID": "CUST-DEMO-01",
      "churn_prediction": "No",
      "churn_probability": 0.142,
      "risk_level": "Low Risk",
      "top_risk_factors": [
        "Stabilized by two year contract",
        "Long-tenured loyalty (>= 48 months)"
      ],
      "recommended_action": "Standard proactive check-in & loyalty perks"
    }
  ]
}
```
