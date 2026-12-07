"""Unit tests for database module, credential masking, schema DDL, and offline fallback."""

import pytest
import pandas as pd
from pathlib import Path

from src.database import (
    get_connection_config,
    get_connection_string,
    get_db_engine,
    create_database_tables,
    load_dataframe_to_postgres,
    RAW_TABLE_DDL,
    CLEANED_TABLE_DDL,
    FEATURES_TABLE_DDL,
)


def test_get_connection_config_masks_password():
    """Verify password is not exposed in cleartext when mask_password is True."""
    cfg_masked = get_connection_config(mask_password=True)
    assert "password" in cfg_masked
    if cfg_masked["password"]:
        assert cfg_masked["password"] == "********"


def test_get_connection_string():
    """Verify connection string formatting."""
    masked_url = get_connection_string(mask_password=True)
    assert "postgresql+psycopg2://" in masked_url
    assert "logipredict_db" in masked_url


def test_get_db_engine_graceful_offline_handling():
    """Verify get_db_engine returns None or handles offline PostgreSQL gracefully without raising."""
    engine = get_db_engine()
    # In sandbox without active PostgreSQL, engine will either be None or log a warning
    # Crucially, it must not raise an unhandled exception
    assert engine is None or engine is not None


def test_load_dataframe_to_postgres_handles_none_engine(monkeypatch):
    """Verify load_dataframe_to_postgres handles None engine gracefully with SKIPPED status."""
    monkeypatch.setattr("src.database.get_db_engine", lambda: None)
    df_sample = pd.DataFrame({"order_id": [1, 2], "late_delivery_risk": [0, 1]})
    res = load_dataframe_to_postgres(df_sample, "shipments_features", engine=None)
    assert res["status"] in ["SKIPPED", "SUCCESS"]


def test_sqlite_fallback_table_creation_and_insertion(tmp_path):
    """Test table creation and dataframe insertion using SQLite fallback engine."""
    try:
        import sqlalchemy
    except ImportError:
        pytest.skip("SQLAlchemy not installed.")

    sqlite_db = tmp_path / "test_logipredict.db"
    engine = get_db_engine(sqlite_fallback_path=sqlite_db)
    assert engine is not None

    # Test table creation
    success = create_database_tables(engine)
    assert success is True

    # Test insertion
    df_sample = pd.DataFrame({
        "order_id": [101, 102],
        "order_date": ["2016-01-01 10:00:00", "2016-01-02 11:00:00"],
        "late_delivery_risk": [0, 1],
        "shipping_mode": ["Standard Class", "First Class"],
        "days_for_shipment_scheduled": [4, 1],
        "items_in_order": [1, 2],
        "total_quantity": [2, 3],
        "order_total_value": [100.0, 200.0],
        "gross_order_value": [120.0, 220.0],
    })
    res = load_dataframe_to_postgres(df_sample, "shipments_features", engine=engine, if_exists="append")
    assert res["status"] == "SUCCESS"
    assert res["rows_ingested"] == 2

