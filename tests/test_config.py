from __future__ import annotations

from src.config import BASE_DIR, REQUIRED_CUSTOMER_COLUMNS


def test_config_paths_and_required_columns():
    assert BASE_DIR.exists()
    assert len(REQUIRED_CUSTOMER_COLUMNS) == 19
    assert "MonthlyCharges" in REQUIRED_CUSTOMER_COLUMNS
