from __future__ import annotations

import pandas as pd
import pytest

from src.data_processing import ChurnDataPreprocessor


def test_extract_target_variants_and_errors():
    df = pd.DataFrame({"Churn": ["yes", "NO", "1", "0", "true", "false"]})
    y = ChurnDataPreprocessor.extract_target(df)
    assert list(y) == [1, 0, 1, 0, 1, 0]

    with pytest.raises(ValueError, match="Churn"):
        ChurnDataPreprocessor.extract_target(pd.DataFrame({"x": [1]}))

    with pytest.raises(ValueError, match="Unsupported Churn"):
        ChurnDataPreprocessor.extract_target(pd.DataFrame({"Churn": ["maybe"]}))
