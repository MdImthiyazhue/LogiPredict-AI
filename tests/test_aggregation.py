"""Unit tests for order-level aggregation and order consistency validation."""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path

from src.aggregation import (
    validate_order_consistency,
    aggregate_order_level,
    generate_aggregation_report,
    run_aggregation_pipeline,
)


@pytest.fixture
def sample_line_items_dataframe() -> pd.DataFrame:
    """Create synthetic multi-item orders for aggregation testing."""
    records = [
        # Order 1: 2 line items, on-time
        {
            "order_id": 1001,
            "order_date": "2016-03-15 10:00:00",
            "shipping_mode": "Standard Class",
            "days_for_shipment_scheduled": 4,
            "customer_segment": "Consumer",
            "customer_country": "EE. UU.",
            "customer_state": "CA",
            "customer_city": "Los Angeles",
            "customer_zipcode": "90001",
            "market": "USCA",
            "order_region": "West of USA",
            "order_country": "Estados Unidos",
            "order_state": "California",
            "order_city": "Los Angeles",
            "type": "DEBIT",
            "latitude": 34.05,
            "longitude": -118.25,
            "order_item_quantity": 2,
            "order_item_total": 100.0,
            "sales": 120.0,
            "order_item_discount": 20.0,
            "order_item_product_price": 60.0,
            "order_item_discount_rate": 0.1667,
            "order_profit_per_order": 30.0,
            "category_name": "Sporting Goods",
            "department_name": "Fitness",
            "product_name": "Yoga Mat",
            "late_delivery_risk": 0,
        },
        {
            "order_id": 1001,
            "order_date": "2016-03-15 10:00:00",
            "shipping_mode": "Standard Class",
            "days_for_shipment_scheduled": 4,
            "customer_segment": "Consumer",
            "customer_country": "EE. UU.",
            "customer_state": "CA",
            "customer_city": "Los Angeles",
            "customer_zipcode": "90001",
            "market": "USCA",
            "order_region": "West of USA",
            "order_country": "Estados Unidos",
            "order_state": "California",
            "order_city": "Los Angeles",
            "type": "DEBIT",
            "latitude": 34.05,
            "longitude": -118.25,
            "order_item_quantity": 1,
            "order_item_total": 50.0,
            "sales": 50.0,
            "order_item_discount": 0.0,
            "order_item_product_price": 50.0,
            "order_item_discount_rate": 0.0,
            "order_profit_per_order": 15.0,
            "category_name": "Apparel",
            "department_name": "Fitness",
            "product_name": "Running Shirt",
            "late_delivery_risk": 0,
        },
        # Order 2: 1 line item, late
        {
            "order_id": 1002,
            "order_date": "2016-08-20 14:30:00",
            "shipping_mode": "First Class",
            "days_for_shipment_scheduled": 1,
            "customer_segment": "Corporate",
            "customer_country": "Puerto Rico",
            "customer_state": "PR",
            "customer_city": "Caguas",
            "customer_zipcode": "00725",
            "market": "Europe",
            "order_region": "Western Europe",
            "order_country": "Francia",
            "order_state": "Ile-de-France",
            "order_city": "Paris",
            "type": "PAYMENT",
            "latitude": 18.22,
            "longitude": -66.03,
            "order_item_quantity": 3,
            "order_item_total": 300.0,
            "sales": 300.0,
            "order_item_discount": 0.0,
            "order_item_product_price": 100.0,
            "order_item_discount_rate": 0.0,
            "order_profit_per_order": 80.0,
            "category_name": "Footwear",
            "department_name": "Apparel",
            "product_name": "Sneakers",
            "late_delivery_risk": 1,
        },
    ]
    return pd.DataFrame(records)


def test_validate_order_consistency_clean(sample_line_items_dataframe):
    """Verify that consistent multi-item orders pass without dropping any records."""
    df_valid, stats = validate_order_consistency(sample_line_items_dataframe)
    assert len(df_valid) == 3
    assert stats["inconsistent_order_count"] == 0
    assert stats["consistency_rate_pct"] == 100.0


def test_validate_order_consistency_detects_conflict(sample_line_items_dataframe):
    """Verify that contradictory target labels or shipping modes within an order are purged."""
    corrupted_df = sample_line_items_dataframe.copy()
    # Introduce conflicting target label for order 1001
    corrupted_df.loc[1, "late_delivery_risk"] = 1

    df_valid, stats = validate_order_consistency(corrupted_df)

    # Order 1001 has conflict, should be excluded
    assert stats["inconsistent_order_count"] == 1
    assert 1001 in stats["inconsistent_order_sample"]
    assert stats["retained_unique_orders"] == 1
    assert df_valid["order_id"].iloc[0] == 1002


def test_aggregate_order_level_numerical(sample_line_items_dataframe):
    """Verify all numerical order-level aggregations compute correct values."""
    df_order, stats = aggregate_order_level(sample_line_items_dataframe)

    assert len(df_order) == 2
    assert "order_id" in df_order.columns

    # Order 1001 checks (2 items)
    ord_1 = df_order[df_order["order_id"] == 1001].iloc[0]
    assert ord_1["items_in_order"] == 2
    assert ord_1["total_quantity"] == 3  # 2 + 1
    assert ord_1["order_total_value"] == 150.0  # 100.0 + 50.0
    assert ord_1["gross_order_value"] == 170.0  # 120.0 + 50.0
    assert ord_1["total_discount"] == 20.0  # 20.0 + 0.0
    assert ord_1["average_item_price"] == 55.0  # (60 + 50) / 2
    assert ord_1["total_order_profit"] == 45.0  # 30.0 + 15.0
    assert ord_1["unique_categories"] == 2
    assert ord_1["unique_departments"] == 1
    assert ord_1["unique_products"] == 2
    assert ord_1["late_delivery_risk"] == 0


def test_aggregate_order_level_preserves_target_and_id(sample_line_items_dataframe):
    """Verify target is strictly 0 or 1 and order_id is retained."""
    df_order, stats = aggregate_order_level(sample_line_items_dataframe)

    assert set(df_order["late_delivery_risk"].unique()) == {0, 1}
    assert "order_id" in df_order.columns
    assert df_order["order_id"].nunique() == len(df_order)


def test_generate_aggregation_report(tmp_path):
    """Verify aggregation report creation in Markdown format."""
    consistency_stats = {
        "initial_item_records": 100,
        "initial_unique_orders": 40,
        "inconsistent_order_count": 0,
        "consistency_rate_pct": 100.0,
    }
    agg_stats = {
        "aggregated_order_count": 40,
        "target_distribution": {0: 18, 1: 22},
        "target_proportions": {0: 0.45, 1: 0.55},
    }
    report_file = tmp_path / "agg_report.md"
    rep = generate_aggregation_report(consistency_stats, agg_stats, report_file)
    assert report_file.exists()
    assert "LogiPredict AI" in rep
    assert "40" in rep

