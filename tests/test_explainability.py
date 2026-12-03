from __future__ import annotations

from sklearn.linear_model import LogisticRegression

from src.explainability import (
    explain_customer_risk,
    extract_top_features,
    get_retention_strategy,
)


def test_extract_top_features_from_linear_model():
    model = LogisticRegression()
    model.coef_ = [[0.1, -0.8, 0.5]]
    top = extract_top_features(model, ["f1", "f2", "f3"], top_n=2)
    assert len(top) == 2
    assert top[0]["feature"] == "f2"


def test_explain_customer_risk_and_retention():
    record = {
        "Contract": "Month-to-month",
        "tenure": 3,
        "MonthlyCharges": 95.0,
        "InternetService": "Fiber optic",
        "TechSupport": "No",
        "PaymentMethod": "Electronic check",
    }
    drivers = explain_customer_risk(record, 0.85)
    assert len(drivers) >= 3
    action = get_retention_strategy("High Risk", record)
    assert "Tech Support" in action
