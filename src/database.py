"""LogiPredict AI - PostgreSQL Database Integration Module.

Phase 2: Database Schema Management, Ingestion & Transactional Integrity.

Connects to PostgreSQL (database: logipredict_db) using SQLAlchemy and python-dotenv.
Manages three operational tables:
1. shipments_raw (Raw supply chain records)
2. shipments_cleaned (Cleaned line-item records)
3. shipments_features (Consolidated order-level feature dataset with order_id PK)

Handles connection failures gracefully so that local environments without an active
PostgreSQL instance continue pipeline execution without crashing.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
from dotenv import load_dotenv

logger = logging.getLogger("logipredict.database")

# Load environment variables from .env file if present
load_dotenv()

# Database environment variables
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME", "logipredict_db")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "")

# DDL Schema definitions
RAW_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS shipments_raw (
    order_item_id BIGINT PRIMARY KEY,
    order_id BIGINT NOT NULL,
    order_date VARCHAR(64),
    shipping_date VARCHAR(64),
    shipping_mode VARCHAR(64),
    days_for_shipment_scheduled INT,
    days_for_shipping_real INT,
    delivery_status VARCHAR(64),
    late_delivery_risk INT,
    sales NUMERIC(12, 2),
    order_item_total NUMERIC(12, 2),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""

CLEANED_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS shipments_cleaned (
    row_id BIGSERIAL PRIMARY KEY,
    order_id BIGINT NOT NULL,
    order_date TIMESTAMP NOT NULL,
    shipping_mode VARCHAR(64) NOT NULL,
    days_for_shipment_scheduled INT NOT NULL,
    late_delivery_risk INT NOT NULL,
    order_item_quantity INT NOT NULL,
    sales NUMERIC(12, 2),
    order_item_total NUMERIC(12, 2),
    customer_country VARCHAR(64),
    customer_state VARCHAR(64),
    customer_city VARCHAR(128),
    order_country VARCHAR(64),
    order_state VARCHAR(128),
    order_city VARCHAR(128),
    market VARCHAR(64),
    order_region VARCHAR(64),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""

FEATURES_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS shipments_features (
    order_id BIGINT PRIMARY KEY,
    order_date TIMESTAMP NOT NULL,
    late_delivery_risk INT NOT NULL,
    shipping_mode VARCHAR(64) NOT NULL,
    days_for_shipment_scheduled INT NOT NULL,
    items_in_order INT NOT NULL,
    total_quantity INT NOT NULL,
    order_total_value NUMERIC(12, 2) NOT NULL,
    gross_order_value NUMERIC(12, 2) NOT NULL,
    total_discount NUMERIC(12, 2),
    average_item_price NUMERIC(12, 2),
    average_discount_rate NUMERIC(8, 4),
    total_order_profit NUMERIC(12, 2),
    unique_categories INT,
    unique_departments INT,
    unique_products INT,
    order_year INT,
    order_month INT,
    order_quarter INT,
    order_day INT,
    order_dayofweek INT,
    order_hour INT,
    is_weekend INT,
    order_time_of_day VARCHAR(32),
    is_expedited_shipping INT,
    is_multi_item_order INT,
    average_quantity_per_item NUMERIC(8, 2),
    effective_discount_ratio NUMERIC(8, 4),
    order_profit_margin NUMERIC(8, 4),
    is_domestic_destination INT,
    is_same_state INT,
    customer_country VARCHAR(64),
    customer_state VARCHAR(64),
    customer_city VARCHAR(128),
    customer_zipcode VARCHAR(32),
    customer_segment VARCHAR(64),
    market VARCHAR(64),
    order_region VARCHAR(64),
    order_country VARCHAR(64),
    order_state VARCHAR(128),
    order_city VARCHAR(128),
    type VARCHAR(64),
    latitude NUMERIC(10, 6),
    longitude NUMERIC(10, 6),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""


def get_connection_config(mask_password: bool = True) -> Dict[str, str]:
    """Retrieve database connection parameters safely without credential exposure.

    Parameters
    ----------
    mask_password : bool, optional
        Whether to mask password for logging, by default True.

    Returns
    -------
    Dict[str, str]
        Database connection dictionary.
    """
    load_dotenv(override=True)
    host = os.getenv("DB_HOST", DB_HOST)
    port = os.getenv("DB_PORT", DB_PORT)
    database = os.getenv("DB_NAME", DB_NAME)
    user = os.getenv("DB_USER", DB_USER)
    pwd = os.getenv("DB_PASSWORD", DB_PASSWORD)

    return {
        "host": host,
        "port": port,
        "database": database,
        "user": user,
        "password": "********" if (mask_password and pwd) else pwd,
    }


def get_connection_url(mask_password: bool = False, db_name: Optional[str] = None) -> Any:
    """Construct an RFC 3986 compliant SQLAlchemy URL using URL.create().

    Constructs the database URL from separate constituent fields, ensuring
    special characters such as '@', '#', '/', and ':' in credentials are
    automatically percent-encoded without manual string concatenation.

    Parameters
    ----------
    mask_password : bool, optional
        Whether to mask password for display, by default False.
    db_name : Optional[str], optional
        Database name override, by default None.

    Returns
    -------
    URL
        SQLAlchemy URL object.
    """
    from sqlalchemy.engine import URL

    load_dotenv(override=True)
    host = os.getenv("DB_HOST", DB_HOST)
    raw_port = os.getenv("DB_PORT", DB_PORT)
    port = int(raw_port) if raw_port and str(raw_port).isdigit() else 5432
    database = db_name if db_name is not None else os.getenv("DB_NAME", DB_NAME)
    user = os.getenv("DB_USER", DB_USER)
    pwd = "********" if mask_password else os.getenv("DB_PASSWORD", DB_PASSWORD)

    return URL.create(
        drivername="postgresql+psycopg2",
        username=user,
        password=pwd,
        host=host,
        port=port,
        database=database,
    )


def get_connection_string(mask_password: bool = False, db_name: Optional[str] = None) -> str:
    """Generate SQLAlchemy connection URL string for PostgreSQL.

    Constructs URL using `URL.create()` and renders as an RFC 3986 compliant string.

    Parameters
    ----------
    mask_password : bool, optional
        Whether to mask password, by default False.
    db_name : Optional[str], optional
        Database name override, by default None.

    Returns
    -------
    str
        PostgreSQL connection string.
    """
    url = get_connection_url(mask_password=mask_password, db_name=db_name)
    return url.render_as_string(hide_password=mask_password)


def get_db_engine(sqlite_fallback_path: Path | str | None = None) -> Any:
    """Create a database engine with fallback handling.

    Parameters
    ----------
    sqlite_fallback_path : Path | str | None, optional
        Optional SQLite fallback path for testing environments without PostgreSQL.

    Returns
    -------
    Any
        SQLAlchemy engine or None if unavailable.
    """
    try:
        import sqlalchemy
    except ImportError:
        logger.warning(
            "SQLAlchemy is not installed in the current environment. "
            "Install sqlalchemy and psycopg2-binary to enable PostgreSQL integration."
        )
        return None

    # If SQLite fallback explicitly requested
    if sqlite_fallback_path:
        sqlite_url = f"sqlite:///{Path(sqlite_fallback_path).resolve()}"
        logger.info("Using SQLite fallback engine at %s", sqlite_url)
        return sqlalchemy.create_engine(sqlite_url)

    # Attempt PostgreSQL connection using URL.create()
    conn_url = get_connection_url(mask_password=False)
    masked_url = get_connection_string(mask_password=True)
    logger.info("Attempting connection to PostgreSQL at %s...", masked_url)

    try:
        engine = sqlalchemy.create_engine(
            conn_url,
            pool_pre_ping=True,
            connect_args={"connect_timeout": 3},
        )
        # Test connection
        with engine.connect() as conn:
            conn.execute(sqlalchemy.text("SELECT 1"))
        logger.info("Successfully connected to PostgreSQL database '%s'.", conn_url.database)
        return engine
    except Exception as e:
        logger.warning(
            "Could not connect to PostgreSQL instance at %s:%s (Error: %s). "
            "Database integration will be skipped gracefully. Pipeline will proceed.",
            conn_url.host,
            conn_url.port,
            str(e),
        )
        return None


def create_database_tables(engine: Any) -> bool:
    """Initialize relational database tables and primary key constraints.

    Parameters
    ----------
    engine : Any
        SQLAlchemy engine.

    Returns
    -------
    bool
        True if tables created successfully, False otherwise.
    """
    if engine is None:
        logger.warning("No database engine available. Table creation skipped.")
        return False

    try:
        import sqlalchemy
        with engine.begin() as conn:
            logger.info("Creating database tables if not exists...")
            # For SQLite compatibility in tests, adjust BIGSERIAL
            if "sqlite" in str(engine.url):
                conn.execute(sqlalchemy.text(RAW_TABLE_DDL.replace("NUMERIC(12, 2)", "REAL")))
                conn.execute(
                    sqlalchemy.text(
                        CLEANED_TABLE_DDL.replace("BIGSERIAL PRIMARY KEY", "INTEGER PRIMARY KEY AUTOINCREMENT")
                        .replace("NUMERIC(12, 2)", "REAL")
                    )
                )
                conn.execute(
                    sqlalchemy.text(
                        FEATURES_TABLE_DDL.replace("NUMERIC(12, 2)", "REAL")
                        .replace("NUMERIC(8, 4)", "REAL")
                        .replace("NUMERIC(8, 2)", "REAL")
                        .replace("NUMERIC(10, 6)", "REAL")
                    )
                )
            else:
                conn.execute(sqlalchemy.text(RAW_TABLE_DDL))
                conn.execute(sqlalchemy.text(CLEANED_TABLE_DDL))
                conn.execute(sqlalchemy.text(FEATURES_TABLE_DDL))
        logger.info("Database tables initialized successfully.")
        return True
    except Exception as e:
        logger.error("Failed to initialize database tables: %s", str(e))
        return False


def load_dataframe_to_postgres(
    df: pd.DataFrame,
    table_name: str,
    engine: Any = None,
    if_exists: str = "append",
) -> Dict[str, Any]:
    """Safely load DataFrame into database table using transactions and conflict prevention.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to ingest.
    table_name : str
        Target table name.
    engine : Any, optional
        SQLAlchemy engine. If None, attempts get_db_engine().
    if_exists : str, optional
        How to handle existing table ('append', 'replace'), by default 'append'.

    Returns
    -------
    Dict[str, Any]
        Ingestion outcome summary.
    """
    if engine is None:
        engine = get_db_engine()

    if engine is None:
        logger.info(
            "Skipping ingestion into table '%s': Database engine unavailable (PostgreSQL offline or unconfigured).",
            table_name,
        )
        return {
            "status": "SKIPPED",
            "table_name": table_name,
            "rows_ingested": 0,
            "reason": "Database connection unavailable (PostgreSQL offline or credentials unconfigured).",
        }

    try:
        logger.info("Ingesting %s rows into '%s'...", f"{len(df):,}", table_name)
        # Use chunksize for memory-efficient bulk insertion
        with engine.begin() as conn:
            df.to_sql(
                name=table_name,
                con=conn,
                if_exists=if_exists,
                index=False,
                chunksize=5000,
            )
        logger.info("Successfully ingested %s rows into '%s'.", f"{len(df):,}", table_name)
        return {
            "status": "SUCCESS",
            "table_name": table_name,
            "rows_ingested": len(df),
        }
    except Exception as e:
        logger.error("Failed to ingest data into table '%s': %s", table_name, str(e))
        return {
            "status": "FAILED",
            "table_name": table_name,
            "rows_ingested": 0,
            "error": str(e),
        }


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logger.info("Database configuration: %s", get_connection_config(mask_password=True))
    eng = get_db_engine()
    if eng:
        create_database_tables(eng)
    else:
        logger.info("PostgreSQL is not currently running. Non-database pipeline will execute normally.")

