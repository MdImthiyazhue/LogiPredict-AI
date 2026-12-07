"""Unit tests for structural, business rule, and data leakage validation."""

import pytest
import pandas as pd
import numpy as np

from src.validation import (
    assert_no_data_leakage,
    validate_structural_integrity,
    validate_business_rules,
    run_full_validation,
    PROHIBITED_LEAKAGE_COLUMNS,
)


@pytest.fixture
def clean_order_level_data() -> pd.DataFrame:
    """Create a minimal clean order-level DataFrame."""
    return pd.DataFrame({
        "order_id": [1, 2, 3],
        "order_date": ["2016-01-01", "2016-01-02", "2016-01-03"],
        "shipping_mode": ["Standard Class", "Second Class", "First Class"],
        "days_for_shipment_scheduled": [4, 2, 1],
        "items_in_order": [1, 2, 1],
        "total_quantity": [2, 4, 1],
        "late_delivery_risk": [0, 1, 0],
    })


def test_assert_no_data_leakage_passes_clean():
    """Verify assertion passes on a clean feature matrix without leakage columns."""
    df_clean_features = pd.DataFrame({
        "days_for_shipment_scheduled": [4, 2],
        "items_in_order": [1, 2],
        "order_total_value": [100.0, 200.0],
    })
    # Should not raise
    assert_no_data_leakage(df_clean_features)


def test_assert_no_data_leakage_raises_on_prohibited():
    """Verify assertion raises AssertionError when prohibited columns are present."""
    for col in PROHIBITED_LEAKAGE_COLUMNS:
        df_leaky = pd.DataFrame({col: [1, 2], "safe_feature": [3, 4]})
        with pytest.raises(AssertionError, match="CRITICAL DATA LEAKAGE VIOLATION"):
            assert_no_data_leakage(df_leaky)


def test_validate_structural_integrity_passes(clean_order_level_data):
    """Verify structural integrity passes on valid data."""
    res = validate_structural_integrity(clean_order_level_data)
    assert res["status"] == "PASSED"
    assert res["duplicate_order_ids"] == 0
    assert res["total_nulls"] == 0


def test_validate_structural_integrity_raises_on_duplicates(clean_order_level_data):
    """Verify error is raised on duplicate order_id."""
    df_dupe = clean_order_level_data.copy()
    df_dupe.loc[1, "order_id"] = 1  # Duplicate order_id 1
    with pytest.raises(ValueError, match="Duplicate order IDs detected"):
        validate_structural_integrity(df_dupe)


def test_validate_structural_integrity_raises_on_nulls(clean_order_level_data):
    """Verify error is raised on unexpected null values."""
    df_null = clean_order_level_data.copy()
    df_null.loc[0, "items_in_order"] = np.nan
    with pytest.raises(ValueError, match="Unexpected missing values detected"):
        validate_structural_integrity(df_null)


def test_validate_business_rules_passes(clean_order_level_data):
    """Verify business rules pass on valid logistics metrics."""
    res = validate_business_rules(clean_order_level_data)
    assert res["status"] == "PASSED"


def test_validate_business_rules_raises_on_invalid_mode(clean_order_level_data):
    """Verify error is raised on unexpected shipping mode."""
    df_bad = clean_order_level_data.copy()
    df_bad.loc[0, "shipping_mode"] = "Hyperloop Delivery"
    with pytest.raises(ValueError, match="unexpected shipping_mode"):
        validate_business_rules(df_bad)


def test_run_full_validation_end_to_end(clean_order_level_data):
    """Verify full validation suite runs cleanly with separate predictor matrix."""
    X = clean_order_level_data.drop(columns=["order_id", "late_delivery_risk"])
    res = run_full_validation(clean_order_level_data, df_predictors=X)
    assert res["validation_passed"] is True

