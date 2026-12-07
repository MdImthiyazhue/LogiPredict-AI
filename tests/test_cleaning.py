"""Unit and integration test suite for the LogiPredict AI data cleaning module.

Tests cover:
- Correct dataset loading and schema validation
- Duplicate column removal
- Constant, masked, and PII column pruning
- Canceled and fraudulent record exclusion
- Target validation (binary {0, 1})
- Data leakage column exclusion from predictors
- Preservation of intermediate Order Id
- Missing value audit
- Output file generation and metadata validation
"""

from pathlib import Path
import json
import pytest
import pandas as pd
import numpy as np

from src.cleaning import (
    load_raw_data,
    filter_valid_orders,
    drop_unwanted_columns,
    handle_missing_values,
    standardize_types_and_names,
    separate_features_and_target,
    run_cleaning_pipeline,
    to_snake_case,
    RAW_COLUMNS,
    REDUNDANT_COLUMNS,
    CONSTANT_EMPTY_MASKED_COLUMNS,
    PII_IRRELEVANT_COLUMNS,
    DATA_LEAKAGE_COLUMNS,
    TARGET_COLUMN,
)


@pytest.fixture
def sample_raw_dataframe() -> pd.DataFrame:
    """Create a minimal synthetic raw DataFrame matching the 53-column schema."""
    data = {col: ["valid_val"] * 6 for col in RAW_COLUMNS}

    # Numeric and financial columns
    for col in [
        "Days for shipping (real)", "Days for shipment (scheduled)", "Benefit per order",
        "Sales per customer", "Order Item Discount", "Order Item Discount Rate",
        "Order Item Product Price", "Order Item Profit Ratio", "Order Item Quantity",
        "Sales", "Order Item Total", "Order Profit Per Order", "Product Price",
        "Latitude", "Longitude"
    ]:
        data[col] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]

    # Categorical and integer codes
    data["Category Id"] = [1, 2, 3, 4, 5, 6]
    data["Product Category Id"] = [1, 2, 3, 4, 5, 6]
    data["Department Id"] = [10, 20, 30, 40, 50, 60]
    data["Customer Id"] = [101, 102, 103, 104, 105, 106]
    data["Order Customer Id"] = [101, 102, 103, 104, 105, 106]
    data["Order Id"] = [1001, 1002, 1003, 1004, 1005, 1006]
    data["Order Item Id"] = [2001, 2002, 2003, 2004, 2005, 2006]
    data["Order Item Cardprod Id"] = [301, 302, 303, 304, 305, 306]
    data["Product Card Id"] = [301, 302, 303, 304, 305, 306]

    # Target and delivery outcomes
    # Rows: 0: on-time, 1: late, 2: advance, 3: canceled, 4: fraud, 5: corrupted zip
    data["Delivery Status"] = [
        "Shipping on time", "Late delivery", "Advance shipping",
        "Shipping canceled", "Shipping canceled", "Late delivery"
    ]
    data["Order Status"] = [
        "COMPLETE", "PENDING", "PROCESSING",
        "CANCELED", "SUSPECTED_FRAUD", "COMPLETE"
    ]
    data["Late_delivery_risk"] = [0, 1, 0, 0, 0, 1]

    # Customer and order dates
    data["order date (DateOrders)"] = [
        "1/1/2016 10:00", "2/1/2016 11:00", "3/1/2016 12:00",
        "4/1/2016 13:00", "5/1/2016 14:00", "6/1/2016 15:00"
    ]
    data["shipping date (DateOrders)"] = [
        "1/3/2016 10:00", "2/4/2016 11:00", "3/2/2016 12:00",
        "4/5/2016 13:00", "5/6/2016 14:00", "6/8/2016 15:00"
    ]

    # Postal codes
    data["Customer Zipcode"] = [725.0, 95125.0, 90027.0, 725.0, 725.0, np.nan]
    data["Order Zipcode"] = [np.nan] * 6

    # Masked & Constant
    data["Customer Email"] = ["XXXXXXXXX"] * 6
    data["Customer Password"] = ["XXXXXXXXX"] * 6
    data["Product Status"] = [0] * 6
    data["Product Description"] = [np.nan] * 6

    return pd.DataFrame(data)


def test_to_snake_case():
    """Verify snake_case conversion logic handles whitespace, parens, and casing."""
    assert to_snake_case("Days for shipment (scheduled)") == "days_for_shipment_scheduled"
    assert to_snake_case("order date (DateOrders)") == "order_date"
    assert to_snake_case("Order Customer Id") == "order_customer_id"
    assert to_snake_case("Late_delivery_risk") == "late_delivery_risk"
    assert to_snake_case("Type") == "type"


def test_load_raw_data_valid():
    """Test loading the real raw CSV dataset."""
    raw_path = Path("data/raw/DataCoSupplyChainDataset.csv")
    if not raw_path.exists():
        pytest.skip("Raw dataset not present in workspace.")
    df = load_raw_data(raw_path)
    assert len(df) == 180519
    assert len(df.columns) == 53
    assert "Late_delivery_risk" in df.columns
    assert "Order Id" in df.columns


def test_load_raw_data_missing_file_raises():
    """Verify FileNotFoundError is raised when file does not exist."""
    with pytest.raises(FileNotFoundError):
        load_raw_data("data/raw/non_existent_dataset.csv")


def test_load_raw_data_schema_mismatch(tmp_path):
    """Verify ValueError is raised if raw CSV does not match expected schema."""
    fake_csv = tmp_path / "corrupted_raw.csv"
    pd.DataFrame({"A": [1, 2], "B": [3, 4]}).to_csv(fake_csv, index=False)
    with pytest.raises(ValueError, match="missing expected columns"):
        load_raw_data(fake_csv)


def test_filter_valid_orders_excludes_canceled_and_fraud(sample_raw_dataframe):
    """Verify that canceled and suspected-fraud records are purged."""
    df_filtered, stats = filter_valid_orders(sample_raw_dataframe)

    # In sample: rows 3 (canceled) and 4 (fraud) should be removed
    # row 5 has corrupted zipcode (NaN), so that is also purged
    assert stats["canceled_records_removed"] == 2
    assert stats["invalid_records_removed"] == 1
    assert stats["final_rows"] == 3

    assert not df_filtered["Delivery Status"].isin(["Shipping canceled"]).any()
    assert not df_filtered["Order Status"].isin(["CANCELED", "SUSPECTED_FRAUD"]).any()


def test_filter_valid_orders_target_validation(sample_raw_dataframe):
    """Verify target column contains only 0 and 1, and raises on invalid target."""
    df_filtered, stats = filter_valid_orders(sample_raw_dataframe)
    assert set(df_filtered["Late_delivery_risk"].unique()).issubset({0, 1})

    # Test error on invalid target value
    corrupted_df = sample_raw_dataframe.copy()
    corrupted_df.loc[0, "Late_delivery_risk"] = 99
    with pytest.raises(ValueError, match="invalid non-binary values"):
        filter_valid_orders(corrupted_df)


def test_drop_unwanted_columns_duplicates_and_constants(sample_raw_dataframe):
    """Verify redundant duplicate, constant, masked, and PII columns are dropped."""
    df_pruned, stats = drop_unwanted_columns(sample_raw_dataframe)

    for col in REDUNDANT_COLUMNS:
        assert col not in df_pruned.columns, f"Redundant column {col} was not dropped!"

    for col in CONSTANT_EMPTY_MASKED_COLUMNS:
        assert col not in df_pruned.columns, f"Constant/empty column {col} was not dropped!"

    for col in PII_IRRELEVANT_COLUMNS:
        assert col not in df_pruned.columns, f"PII column {col} was not dropped!"


def test_preservation_of_order_id(sample_raw_dataframe):
    """Verify Order Id is preserved while Order Item Id and Customer Id are dropped."""
    df_pruned, stats = drop_unwanted_columns(sample_raw_dataframe)
    assert "Order Id" in df_pruned.columns, "Order Id must be preserved for intermediate aggregation!"
    assert "Order Item Id" not in df_pruned.columns
    assert "Customer Id" not in df_pruned.columns


def test_leakage_columns_strictly_excluded(sample_raw_dataframe):
    """Verify that post-fulfillment leakage columns are strictly removed."""
    df_pruned, stats = drop_unwanted_columns(sample_raw_dataframe)
    for col in DATA_LEAKAGE_COLUMNS:
        assert col not in df_pruned.columns, f"Leakage column {col} was not excluded!"


def test_handle_missing_values(sample_raw_dataframe):
    """Verify handle_missing_values audits and confirms zero remaining nulls."""
    df_filtered, _ = filter_valid_orders(sample_raw_dataframe)
    df_pruned, _ = drop_unwanted_columns(df_filtered)
    df_audited, stats = handle_missing_values(df_pruned)

    assert stats["remaining_nulls_count"] == 0
    assert df_audited.isnull().sum().sum() == 0


def test_standardize_types_and_names(sample_raw_dataframe):
    """Verify datetime parsing, zipcode formatting, and snake_case renaming."""
    df_filtered, _ = filter_valid_orders(sample_raw_dataframe)
    df_pruned, _ = drop_unwanted_columns(df_filtered)
    df_std, stats = standardize_types_and_names(df_pruned)

    # Check snake_case
    assert "order_date" in df_std.columns
    assert "order_id" in df_std.columns
    assert "late_delivery_risk" in df_std.columns
    assert "customer_zipcode" in df_std.columns
    assert "days_for_shipment_scheduled" in df_std.columns

    # Check datetime type
    assert pd.api.types.is_datetime64_any_dtype(df_std["order_date"])

    # Check zero-padded zipcode
    assert (df_std["customer_zipcode"].str.len() == 5).all()
    assert df_std["customer_zipcode"].iloc[0] == "00725"


def test_separate_features_and_target(sample_raw_dataframe):
    """Verify separation into predictors X, target y, and intermediate identifier ids."""
    df_filtered, _ = filter_valid_orders(sample_raw_dataframe)
    df_pruned, _ = drop_unwanted_columns(df_filtered)
    df_std, _ = standardize_types_and_names(df_pruned)

    X, y, ids = separate_features_and_target(df_std)

    assert "late_delivery_risk" not in X.columns
    assert "order_id" not in X.columns
    assert y.name == "late_delivery_risk"
    assert ids.name == "order_id"
    assert len(X) == len(y) == len(ids)
    assert X.shape[1] == 30

    # Test KeyError if target or order_id missing
    with pytest.raises(KeyError, match="Target column"):
        separate_features_and_target(df_std.drop(columns=["late_delivery_risk"]))
    with pytest.raises(KeyError, match="Intermediate identifier"):
        separate_features_and_target(df_std.drop(columns=["order_id"]))


def test_handle_missing_values_raises_on_null():
    """Verify handle_missing_values raises ValueError if unexpected nulls remain."""
    df = pd.DataFrame({"col_a": [1, np.nan], "col_b": ["x", "y"]})
    with pytest.raises(ValueError, match="unexpected missing values"):
        handle_missing_values(df)


def test_run_cleaning_pipeline_custom_paths(sample_raw_dataframe, tmp_path):
    """Verify run_cleaning_pipeline executes end-to-end on custom input and output paths."""
    input_csv = tmp_path / "raw_sample.csv"
    sample_raw_dataframe.to_csv(input_csv, index=False, encoding="latin1")

    output_dir = tmp_path / "processed_output"
    stats = run_cleaning_pipeline(raw_data_path=input_csv, output_dir=output_dir)

    assert (output_dir / "cleaned_shipments.csv").exists()
    assert (output_dir / "cleaning_report.md").exists()
    assert (output_dir / "cleaning_summary.json").exists()
    assert stats["final_row_count"] == 3
    assert stats["original_row_count"] == 6


def test_pipeline_output_generation():
    """Verify the real pipeline outputs generated in data/processed."""
    csv_path = Path("data/processed/cleaned_shipments.csv")
    report_path = Path("data/processed/cleaning_report.md")
    json_path = Path("data/processed/cleaning_summary.json")

    if not csv_path.exists():
        pytest.skip("data/processed is not in the repository. Run `python -m src.cleaning` first.")
    assert report_path.exists(), "cleaning_report.md was not generated!"
    assert json_path.exists(), "cleaning_summary.json was not generated!"

    # Verify JSON summary contents
    with open(json_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    assert summary["original_row_count"] == 180519
    assert summary["final_row_count"] == 172762
    assert summary["canceled_records_removed"] == 7754
    assert summary["invalid_records_removed"] == 3
    assert summary["original_column_count"] == 53
    assert summary["final_column_count"] == 32
    assert summary["missing_values_after_cleaning"] == 0
    assert "order_id" in summary["retained_intermediate_identifiers"]
    assert len(summary["predictor_columns"]) == 30

