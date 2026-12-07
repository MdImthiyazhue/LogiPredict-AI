"""Unit tests for feature engineering, temporal extraction, and categorical transformation."""

import pytest
import pandas as pd
import numpy as np

from src.feature_engineering import (
    engineer_temporal_features,
    engineer_shipping_features,
    engineer_commercial_features,
    engineer_geographical_features,
    build_feature_dataset,
    get_feature_taxonomy,
    CategoricalFeatureTransformer,
)


@pytest.fixture
def sample_order_dataframe() -> pd.DataFrame:
    """Create synthetic order-level DataFrame."""
    return pd.DataFrame({
        "order_id": [1, 2, 3],
        "order_date": ["2016-01-16 08:30:00", "2016-06-25 14:15:00", "2017-02-10 23:45:00"],
        "shipping_mode": ["Standard Class", "First Class", "Same Day"],
        "days_for_shipment_scheduled": [4, 1, 0],
        "items_in_order": [1, 3, 2],
        "total_quantity": [2, 6, 4],
        "order_total_value": [100.0, 300.0, 200.0],
        "gross_order_value": [120.0, 350.0, 200.0],
        "total_discount": [20.0, 50.0, 0.0],
        "average_item_price": [60.0, 58.33, 50.0],
        "average_discount_rate": [0.15, 0.12, 0.0],
        "total_order_profit": [25.0, 60.0, 40.0],
        "unique_categories": [1, 2, 1],
        "unique_departments": [1, 2, 1],
        "unique_products": [1, 3, 2],
        "customer_segment": ["Consumer", "Corporate", "Home Office"],
        "customer_country": ["EE. UU.", "Puerto Rico", "EE. UU."],
        "customer_state": ["CA", "PR", "NY"],
        "customer_city": ["Los Angeles", "Caguas", "New York"],
        "customer_zipcode": ["90001", "00725", "10001"],
        "market": ["USCA", "Europe", "LATAM"],
        "order_region": ["West of USA", "Western Europe", "South America"],
        "order_country": ["Estados Unidos", "Francia", "Colombia"],
        "order_state": ["California", "Ile-de-France", "Bogota"],
        "order_city": ["Los Angeles", "Paris", "Bogota"],
        "type": ["DEBIT", "TRANSFER", "PAYMENT"],
        "latitude": [34.05, 18.22, 40.71],
        "longitude": [-118.25, -66.03, -74.00],
        "late_delivery_risk": [0, 1, 1],
    })


def test_engineer_temporal_features(sample_order_dataframe):
    """Verify temporal feature extraction logic."""
    df_temp = engineer_temporal_features(sample_order_dataframe)

    assert "order_year" in df_temp.columns
    assert "order_month" in df_temp.columns
    assert "order_quarter" in df_temp.columns
    assert "order_day" in df_temp.columns
    assert "order_dayofweek" in df_temp.columns
    assert "order_hour" in df_temp.columns
    assert "is_weekend" in df_temp.columns
    assert "order_time_of_day" in df_temp.columns

    # Check row 0 (2016-01-16 08:30:00 -> Saturday, hour 8, morning)
    row0 = df_temp.iloc[0]
    assert row0["order_year"] == 2016
    assert row0["order_month"] == 1
    assert row0["order_quarter"] == 1
    assert row0["order_day"] == 16
    assert row0["order_hour"] == 8
    assert row0["is_weekend"] == 1
    assert row0["order_time_of_day"] == "morning"


def test_engineer_shipping_features(sample_order_dataframe):
    """Verify shipping SLA engineering."""
    df_ship = engineer_shipping_features(sample_order_dataframe)
    assert "is_expedited_shipping" in df_ship.columns
    # Row 0: Standard Class (0), Row 1: First Class (1), Row 2: Same Day (1)
    assert df_ship["is_expedited_shipping"].tolist() == [0, 1, 1]


def test_engineer_commercial_features(sample_order_dataframe):
    """Verify derived commercial ratio features."""
    df_comm = engineer_commercial_features(sample_order_dataframe)
    assert "is_multi_item_order" in df_comm.columns
    assert "average_quantity_per_item" in df_comm.columns
    assert "effective_discount_ratio" in df_comm.columns
    assert "order_profit_margin" in df_comm.columns

    # Row 1: items=3, qty=6 -> avg=2.0
    assert df_comm.loc[1, "average_quantity_per_item"] == 2.0
    assert df_comm.loc[1, "is_multi_item_order"] == 1


def test_engineer_geographical_features(sample_order_dataframe):
    """Verify domestic destination and origin state indicators."""
    df_geo = engineer_geographical_features(sample_order_dataframe)
    assert "is_domestic_destination" in df_geo.columns
    assert "is_same_state" in df_geo.columns

    # Row 0: destination Estados Unidos (1), Row 1: Francia (0)
    assert df_geo.loc[0, "is_domestic_destination"] == 1
    assert df_geo.loc[1, "is_domestic_destination"] == 0


def test_get_feature_taxonomy():
    """Verify official taxonomy categories exist and are mutually exclusive where appropriate."""
    tax = get_feature_taxonomy()
    assert "target_variable" in tax
    assert "intermediate_identifiers" in tax
    assert "numerical_features" in tax
    assert "low_cardinality_categorical_features" in tax
    assert "high_cardinality_categorical_features" in tax

    # Target must be late_delivery_risk
    assert tax["target_variable"] == ["late_delivery_risk"]
    # ID must be order_id
    assert tax["intermediate_identifiers"] == ["order_id"]


def test_categorical_feature_transformer(sample_order_dataframe):
    """Verify CategoricalFeatureTransformer fits on training and transforms test without leakage."""
    transformer = CategoricalFeatureTransformer(
        low_cardinality_cols=["shipping_mode"],
        high_cardinality_cols=["order_region"],
    )

    # Transform without fit raises error
    with pytest.raises(RuntimeError):
        transformer.transform(sample_order_dataframe)

    # Fit on train (rows 0, 1)
    train_df = sample_order_dataframe.iloc[:2].copy()
    test_df = sample_order_dataframe.iloc[2:].copy()

    transformer.fit(train_df, target_col="late_delivery_risk")
    assert transformer.is_fitted

    transformed_test = transformer.transform(test_df)
    assert "order_region_freq" in transformed_test.columns
    assert "order_region_te" in transformed_test.columns

