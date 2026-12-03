from __future__ import annotations

from typing import Any


def extract_top_features(model: Any, feature_names: list[str], top_n: int = 10) -> list[dict[str, float | str]]:
    """Extract normalized global feature importances from tree or linear models."""
    if hasattr(model, "feature_importances_"):
        raw = [float(v) for v in model.feature_importances_]
    elif hasattr(model, "coef_"):
        raw = [abs(float(v)) for v in model.coef_[0]]
    else:
        return []

    total = sum(raw) or 1.0
    paired = [
        {"feature": name, "importance": round(val / total, 4)}
        for name, val in zip(feature_names, raw)
    ]
    paired.sort(key=lambda item: item["importance"], reverse=True)
    return paired[:top_n]


def explain_customer_risk(record: dict[str, Any], probability: float) -> list[str]:
    """Return human-readable risk drivers for an individual customer profile."""
    drivers: list[str] = []
    contract = str(record.get("Contract", ""))
    tenure = float(record.get("tenure", 0) or 0)
    monthly = float(record.get("MonthlyCharges", 0) or 0)
    internet = str(record.get("InternetService", ""))
    tech_support = str(record.get("TechSupport", ""))
    payment = str(record.get("PaymentMethod", ""))

    if contract == "Month-to-month":
        drivers.append("Month-to-month contract (no lock-in)")
    elif contract in {"One year", "Two year"}:
        drivers.append(f"Stabilized by {contract.lower()} contract")

    if tenure <= 12:
        drivers.append("Early-tenure window (<= 12 months)")
    elif tenure >= 48:
        drivers.append("Long-tenured loyalty (>= 48 months)")

    if monthly >= 80:
        drivers.append(f"High monthly spend (${monthly:.0f}/mo)")

    if internet == "Fiber optic" and tech_support == "No":
        drivers.append("Fiber optic without Tech Support add-on")

    if "Electronic check" in payment:
        drivers.append("Manual Electronic Check payment method")

    if not drivers:
        drivers.append(
            "Elevated composite risk score" if probability >= 0.5 else "Balanced service & billing profile"
        )
    return drivers[:4]


def get_retention_strategy(risk_level: str, record: dict[str, Any]) -> str:
    """Suggest a tailored retention action based on risk band and customer profile."""
    contract = str(record.get("Contract", ""))
    tech_support = str(record.get("TechSupport", ""))

    if risk_level == "High Risk":
        if contract == "Month-to-month" and tech_support == "No":
            return "Offer 20% 6-month loyalty discount + complimentary Tech Support bundle"
        return "Offer 20% retention discount + priority account outreach"
    if risk_level == "Medium Risk":
        return "Offer 1-Year contract upgrade with 10% monthly savings"
    return "Standard proactive check-in & loyalty perks"
