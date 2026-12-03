from __future__ import annotations

from data.generate_data import generate_telecom_churn_data
from src.data_processing import ChurnDataPreprocessor


def test_preprocessor_save_and_load_roundtrip(tmp_path):
    df = generate_telecom_churn_data(n_samples=60, seed=5)
    prep = ChurnDataPreprocessor()
    X1, _ = prep.fit_transform(df)

    path = tmp_path / "prep.pkl"
    prep.save(str(path))
    loaded = ChurnDataPreprocessor.load(str(path))
    X2 = loaded.transform(df)
    assert X1.shape == X2.shape
