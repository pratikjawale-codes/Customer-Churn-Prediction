from __future__ import annotations

from data.generate_data import generate_telecom_churn_data


def test_generated_dataset_has_no_nulls_and_valid_ranges():
    df = generate_telecom_churn_data(n_samples=100, seed=7)
    assert not df.isna().any().any()
    assert (df["tenure"] >= 0).all()
    assert (df["MonthlyCharges"] > 0).all()
