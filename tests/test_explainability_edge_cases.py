from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier

from src.explainability import explain_customer_risk, extract_top_features, get_retention_strategy


def test_extract_top_features_from_tree_and_unknown_model():
    rf = RandomForestClassifier(n_estimators=5, random_state=0)
    rf.fit([[0, 1], [1, 0], [0, 0], [1, 1]], [0, 1, 0, 1])
    top = extract_top_features(rf, ["a", "b"], top_n=2)
    assert len(top) == 2
    assert extract_top_features(object(), ["a", "b"]) == []


def test_explain_customer_risk_neutral_and_low_risk_retention():
    drivers = explain_customer_risk({"tenure": 24, "MonthlyCharges": 50}, 0.25)
    assert drivers == ["Balanced service & billing profile"]
    assert "loyalty" in get_retention_strategy("Low Risk", {}).lower()
    assert "1-Year" in get_retention_strategy("Medium Risk", {})
