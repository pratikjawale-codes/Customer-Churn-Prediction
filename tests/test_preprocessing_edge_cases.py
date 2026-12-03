from __future__ import annotations

import pytest

from data.generate_data import generate_telecom_churn_data
from src.data_processing import ChurnDataPreprocessor


def test_negative_tenure_raises_value_error():
    df = generate_telecom_churn_data(n_samples=5, seed=1)
    df.loc[0, "tenure"] = -3
    prep = ChurnDataPreprocessor()
    with pytest.raises(ValueError, match="non-negative"):
        prep.engineer_features(df)


def test_negative_total_charges_raises_value_error():
    df = generate_telecom_churn_data(n_samples=5, seed=1)
    df.loc[0, "TotalCharges"] = -10.0
    prep = ChurnDataPreprocessor()
    with pytest.raises(ValueError, match="cannot be negative"):
        prep.engineer_features(df)


def test_engineered_columns_present():
    df = generate_telecom_churn_data(n_samples=10, seed=2)
    prep = ChurnDataPreprocessor()
    out = prep.engineer_features(df)
    for col in ("avg_monthly_spend", "has_long_term_contract", "is_auto_pay", "tenure_group"):
        assert col in out.columns
