"""Unit tests for chronological splitting and temporal boundary enforcement."""

import pytest
import pandas as pd
import json
from pathlib import Path

from src.data_splitting import chronological_split, save_splits


@pytest.fixture
def multi_year_order_data() -> pd.DataFrame:
    """Create synthetic order DataFrame across 2015, 2016, 2017, and 2018."""
    records = [
        # Train (2015-2016)
        {"order_id": 1, "order_date": "2015-05-10 10:00:00", "late_delivery_risk": 1, "feature_a": 10},
        {"order_id": 2, "order_date": "2016-11-20 15:30:00", "late_delivery_risk": 0, "feature_a": 20},
        # Validation (H1 2017)
        {"order_id": 3, "order_date": "2017-02-14 09:00:00", "late_delivery_risk": 1, "feature_a": 30},
        {"order_id": 4, "order_date": "2017-06-28 18:00:00", "late_delivery_risk": 0, "feature_a": 40},
        # Test (H2 2017 - Jan 2018)
        {"order_id": 5, "order_date": "2017-08-05 12:00:00", "late_delivery_risk": 1, "feature_a": 50},
        {"order_id": 6, "order_date": "2018-01-15 22:00:00", "late_delivery_risk": 0, "feature_a": 60},
    ]
    return pd.DataFrame(records)


def test_chronological_split_date_boundaries(multi_year_order_data):
    """Verify orders fall into exact Train, Validation, and Test windows."""
    train_df, val_df, test_df, summary = chronological_split(multi_year_order_data)

    assert len(train_df) == 2
    assert len(val_df) == 2
    assert len(test_df) == 2

    # Check order IDs in each partition
    assert set(train_df["order_id"]) == {1, 2}
    assert set(val_df["order_id"]) == {3, 4}
    assert set(test_df["order_id"]) == {5, 6}


def test_chronological_split_zero_order_overlap(multi_year_order_data):
    """Verify zero order overlap across chronological splits."""
    train_df, val_df, test_df, summary = chronological_split(multi_year_order_data)

    train_ids = set(train_df["order_id"])
    val_ids = set(val_df["order_id"])
    test_ids = set(test_df["order_id"])

    assert len(train_ids.intersection(val_ids)) == 0
    assert len(val_ids.intersection(test_ids)) == 0
    assert len(train_ids.intersection(test_ids)) == 0


def test_chronological_split_temporal_ordering(multi_year_order_data):
    """Verify strict chronological sequence (train max < val min < test min)."""
    train_df, val_df, test_df, summary = chronological_split(multi_year_order_data)

    assert train_df["order_date"].max() < val_df["order_date"].min()
    assert val_df["order_date"].max() < test_df["order_date"].min()


def test_save_splits_and_summary_json(multi_year_order_data, tmp_path):
    """Verify save_splits exports all CSV splits and valid JSON metadata."""
    train_df, val_df, test_df, summary = chronological_split(multi_year_order_data)
    paths = save_splits(train_df, val_df, test_df, summary, tmp_path)

    assert paths["train"].exists()
    assert paths["validation"].exists()
    assert paths["test"].exists()
    assert paths["summary"].exists()

    with open(paths["summary"], "r", encoding="utf-8") as f:
        loaded_summary = json.load(f)

    assert loaded_summary["total_orders"] == 6
    assert loaded_summary["leakage_verification"]["zero_order_overlap"] is True
    assert loaded_summary["leakage_verification"]["zero_temporal_overlap"] is True

