# Security Policy

## Reporting Issues
Please report vulnerabilities via [GitHub Issues](https://github.com/pratikjawale-codes/Customer-Churn-Prediction/issues).

## Safeguards
- All numeric inputs (`tenure`, `MonthlyCharges`, `TotalCharges`) are validated as non-negative finite values.
- Batch CSV uploads are capped at 500 rows per request.
- Uses synthetic data only; no real customer PII is stored.
