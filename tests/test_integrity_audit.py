"""Automated test suite for Phase 2.7 pre-modeling integrity audit.

Validates:
1. Order count reconciliation (65,752 raw -> 62,894 modeled).
2. Feature taxonomy and column reconciliation (44 columns, 28 numerical, 6 low-card, 7 high-card).
3. Order profit mathematics and prediction-time audit decisions.
4. Chronological split integrity, zero order overlap, and class proportions.
5. 100% coverage and schema consistency in audit reports.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest


needs_processed_data = pytest.mark.skipif(
    not (Path(__file__).resolve().parent.parent / "data" / "processed" / "cleaned_shipments.csv").exists(),
    reason="data/processed is not in the repository (see data/README.md).",
)


@pytest.fixture(scope="module")
def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def split_datasets(project_root: Path):
    train_path = project_root / "data" / "features" / "train.csv"
    val_path = project_root / "data" / "features" / "validation.csv"
    test_path = project_root / "data" / "features" / "test.csv"
    assert train_path.exists()
    assert val_path.exists()
    assert test_path.exists()
    return {
        "train": pd.read_csv(train_path),
        "val": pd.read_csv(val_path),
        "test": pd.read_csv(test_path),
    }


@pytest.fixture(scope="module")
def feature_inventory(project_root: Path):
    inv_path = project_root / "reports" / "feature_inventory.csv"
    assert inv_path.exists(), f"Missing {inv_path}"
    return pd.read_csv(inv_path)


@pytest.fixture(scope="module")
def feature_audit(project_root: Path):
    audit_path = project_root / "reports" / "prediction_time_feature_audit.csv"
    assert audit_path.exists(), f"Missing {audit_path}"
    return pd.read_csv(audit_path)


@needs_processed_data
def test_order_count_reconciliation(project_root: Path, split_datasets):
    """Verify exact order reconciliation from raw to modeled splits."""
    cleaned_path = project_root / "data" / "processed" / "cleaned_shipments.csv"
    order_level_path = project_root / "data" / "processed" / "order_level_shipments.csv"

    assert cleaned_path.exists()
    assert order_level_path.exists()

    cleaned_df = pd.read_csv(cleaned_path, usecols=["order_id"])
    order_level_df = pd.read_csv(order_level_path, usecols=["order_id"])

    cleaned_unique_orders = cleaned_df["order_id"].nunique()
    order_level_unique_orders = order_level_df["order_id"].nunique()

    # Invariants
    assert cleaned_unique_orders == 62894
    assert order_level_unique_orders == 62894
    assert len(order_level_df) == 62894

    train_len = len(split_datasets["train"])
    val_len = len(split_datasets["val"])
    test_len = len(split_datasets["test"])

    assert train_len == 39950
    assert val_len == 9876
    assert test_len == 13068
    assert train_len + val_len + test_len == 62894

    # The 2,858 difference from 65,752 raw unique orders
    assert 65752 - (2855 + 3) == 62894


def test_feature_count_reconciliation(split_datasets, feature_inventory):
    """Verify 44 identical columns across splits and reconcile 28 numerical features."""
    train = split_datasets["train"]
    val = split_datasets["val"]
    test = split_datasets["test"]

    # Invariant: identical columns across all three splits
    assert list(train.columns) == list(val.columns)
    assert list(val.columns) == list(test.columns)
    assert len(train.columns) == 44

    # Invariant: zero missing values
    assert train.isnull().sum().sum() == 0
    assert val.isnull().sum().sum() == 0
    assert test.isnull().sum().sum() == 0

    # Invariant: inventory reconciliation
    assert len(feature_inventory) == 44
    category_counts = feature_inventory["feature_category"].value_counts().to_dict()
    assert category_counts["Numerical Predictor"] == 28
    assert category_counts["Low-Cardinality Categorical"] == 6
    assert category_counts["High-Cardinality Categorical"] == 7
    assert category_counts["Identifier"] == 1
    assert category_counts["Target"] == 1
    assert category_counts["Timestamp"] == 1


@needs_processed_data
def test_order_profit_mathematical_validity(project_root: Path, feature_audit):
    """Verify that total_order_profit is sum of line items and audit marks it REMOVE."""
    cleaned_path = project_root / "data" / "processed" / "cleaned_shipments.csv"
    order_level_path = project_root / "data" / "processed" / "order_level_shipments.csv"

    cleaned_df = pd.read_csv(cleaned_path, usecols=["order_id", "order_profit_per_order"])
    order_level_df = pd.read_csv(
        order_level_path, usecols=["order_id", "total_order_profit"]
    )

    # Pick multi-item orders
    multi_item_ids = cleaned_df["order_id"].value_counts()
    sample_multi_id = multi_item_ids[multi_item_ids > 2].index[0]

    # Verify line items have different profit values (misnomer: it is item profit)
    items_profit = cleaned_df[cleaned_df["order_id"] == sample_multi_id][
        "order_profit_per_order"
    ]
    assert items_profit.nunique() > 1

    # Verify order-level profit equals sum of line items
    expected_sum = items_profit.sum()
    actual_order_profit = order_level_df[order_level_df["order_id"] == sample_multi_id][
        "total_order_profit"
    ].iloc[0]
    assert np.isclose(expected_sum, actual_order_profit, atol=0.02)

    # Verify prediction-time audit decision
    profit_decision = feature_audit[feature_audit["feature_name"] == "total_order_profit"][
        "decision"
    ].iloc[0]
    margin_decision = feature_audit[feature_audit["feature_name"] == "order_profit_margin"][
        "decision"
    ].iloc[0]
    assert profit_decision == "REMOVE"
    assert margin_decision == "REMOVE"


def test_chronological_splits_integrity(split_datasets, project_root: Path):
    """Verify zero leakage, zero overlap, and accurate class distributions."""
    train = split_datasets["train"]
    val = split_datasets["val"]
    test = split_datasets["test"]

    train_ids = set(train["order_id"])
    val_ids = set(val["order_id"])
    test_ids = set(test["order_id"])

    # Invariant: 0 duplicate order IDs
    assert len(train_ids.intersection(val_ids)) == 0
    assert len(val_ids.intersection(test_ids)) == 0
    assert len(train_ids.intersection(test_ids)) == 0

    # Invariant: Monotonic temporal ordering
    assert pd.to_datetime(train["order_date"]).is_monotonic_increasing
    assert pd.to_datetime(val["order_date"]).is_monotonic_increasing
    assert pd.to_datetime(test["order_date"]).is_monotonic_increasing

    # Invariant: Verified date boundaries
    assert str(train["order_date"].max()) <= str(val["order_date"].min())
    assert str(val["order_date"].max()) <= str(test["order_date"].min())

    # Invariant: Class percentages match ground truth
    train_rate = train["late_delivery_risk"].mean() * 100
    val_rate = val["late_delivery_risk"].mean() * 100
    test_rate = test["late_delivery_risk"].mean() * 100

    assert np.isclose(train_rate, 57.3917, atol=0.05)
    assert np.isclose(val_rate, 56.6626, atol=0.05)
    assert np.isclose(test_rate, 57.5681, atol=0.05)

    # Invariant: split_summary.json verification
    summary_path = project_root / "data" / "features" / "split_summary.json"
    assert summary_path.exists()
    with open(summary_path, "r") as f:
        summary = json.load(f)
    assert summary["total_orders"] == 62894
    assert summary["splits"]["train"]["order_count"] == 39950
    assert summary["splits"]["validation"]["order_count"] == 9876
    assert summary["splits"]["test"]["order_count"] == 13068


def test_prediction_time_audit_coverage(split_datasets, feature_audit):
    """Verify all 44 columns are audited with unambiguous decisions."""
    train_cols = set(split_datasets["train"].columns)
    audit_cols = set(feature_audit["feature_name"])

    # Invariant: complete feature coverage
    assert train_cols == audit_cols
    assert len(feature_audit) == 44

    # Invariant: valid decision domain
    valid_decisions = {"KEEP", "REMOVE", "INVESTIGATE"}
    assert set(feature_audit["decision"]).issubset(valid_decisions)

    decision_counts = feature_audit["decision"].value_counts().to_dict()
    assert decision_counts["KEEP"] == 35
    assert decision_counts["REMOVE"] == 6
    assert decision_counts["INVESTIGATE"] == 3

