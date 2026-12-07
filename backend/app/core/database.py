"""Database connection and session management for LogiPredict AI Backend."""

from __future__ import annotations

import logging
import threading
from contextlib import contextmanager
from typing import Generator, Iterator, Optional
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine, URL
from sqlalchemy.orm import declarative_base, sessionmaker, Session

from backend.app.core import config

logger = logging.getLogger("logipredict.backend.database")

Base = declarative_base()

_engine: Optional[Engine] = None
_SessionLocal: Optional[sessionmaker] = None
_init_lock = threading.Lock()


def get_db_url() -> URL:
    """Construct RFC 3986 compliant SQLAlchemy URL using URL.create()."""
    return URL.create(
        drivername="postgresql+psycopg2",
        username=config.DB_USER,
        password=config.DB_PASSWORD,
        host=config.DB_HOST,
        port=config.DB_PORT,
        database=config.DB_NAME,
    )


def _connect() -> Engine:
    """Open the configured database, or a local SQLite file when PostgreSQL is unreachable."""
    if config.DATABASE_URL:
        # Explicitly configured: a failure here is a configuration error, so do not hide it.
        kwargs = {"connect_args": {"check_same_thread": False}} if config.DATABASE_URL.startswith("sqlite") else {"pool_pre_ping": True}
        engine = create_engine(config.DATABASE_URL, **kwargs)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return engine

    try:
        engine = create_engine(
            get_db_url(),
            pool_size=10,
            max_overflow=20,
            pool_pre_ping=True,
            connect_args={"connect_timeout": 5},
        )
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        logger.info("Connected to PostgreSQL at %s:%s/%s", config.DB_HOST, config.DB_PORT, config.DB_NAME)
        return engine
    except Exception as e:
        logger.warning(
            "PostgreSQL is not reachable at %s:%s (%s). Using local SQLite at %s.",
            config.DB_HOST, config.DB_PORT, type(e).__name__, config.SQLITE_PATH,
        )
        config.SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
        return create_engine(
            f"sqlite:///{config.SQLITE_PATH.as_posix()}",
            connect_args={"check_same_thread": False},
        )


def initialize_database() -> Engine:
    """Connect, create tables, and load the shipment dataset if the database is empty."""
    global _engine, _SessionLocal
    with _init_lock:
        if _engine is not None:
            return _engine

        engine = _connect()
        init_tables(engine)

        # Imported here because bootstrap depends on the ORM models, which import this module.
        from backend.app.core.bootstrap import ensure_shipment_data

        ensure_shipment_data(engine)

        _SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
        _engine = engine
        return engine


def init_tables(engine: Engine) -> None:
    """Ensure predictions_history table and necessary indexes exist."""
    # Table DDL for predictions_history
    ddl = """
    CREATE TABLE IF NOT EXISTS predictions_history (
        id BIGSERIAL PRIMARY KEY,
        prediction_id VARCHAR(64) UNIQUE NOT NULL,
        order_id BIGINT,
        shipping_mode VARCHAR(64) NOT NULL,
        days_for_shipment_scheduled INT NOT NULL,
        order_hour INT,
        order_time_of_day VARCHAR(32),
        order_total_value NUMERIC(12, 2),
        total_quantity INT,
        customer_segment VARCHAR(64),
        market VARCHAR(64),
        order_region VARCHAR(64),
        predicted_probability NUMERIC(6, 4) NOT NULL,
        predicted_class INT NOT NULL,
        risk_category VARCHAR(32) NOT NULL,
        explanation_summary TEXT,
        top_features_json TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """
    try:
        with engine.begin() as conn:
            if "sqlite" in str(engine.url):
                # SQLite-compatible DDL
                sqlite_ddl = """
                CREATE TABLE IF NOT EXISTS predictions_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prediction_id VARCHAR(64) UNIQUE NOT NULL,
                    order_id BIGINT,
                    shipping_mode VARCHAR(64) NOT NULL,
                    days_for_shipment_scheduled INT NOT NULL,
                    order_hour INT,
                    order_time_of_day VARCHAR(32),
                    order_total_value NUMERIC(12, 2),
                    total_quantity INT,
                    customer_segment VARCHAR(64),
                    market VARCHAR(64),
                    order_region VARCHAR(64),
                    predicted_probability NUMERIC(6, 4) NOT NULL,
                    predicted_class INT NOT NULL,
                    risk_category VARCHAR(32) NOT NULL,
                    explanation_summary TEXT,
                    top_features_json TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                """
                conn.execute(text(sqlite_ddl))
            else:
                conn.execute(text(ddl))
                conn.execute(text("CREATE INDEX IF NOT EXISTS idx_pred_hist_created_at ON predictions_history(created_at DESC);"))
                conn.execute(text("CREATE INDEX IF NOT EXISTS idx_pred_hist_order_id ON predictions_history(order_id);"))
    except Exception as err:
        logger.error("Failed to initialize predictions_history table: %s", err)


def get_engine() -> Engine:
    """Return active engine, initializing if necessary."""
    if _engine is None:
        return initialize_database()
    return _engine


@contextmanager
def session_scope() -> Iterator[Session]:
    """Session for code that runs outside a FastAPI request, such as copilot tools."""
    initialize_database()
    assert _SessionLocal is not None
    db = _SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_db() -> Generator[Session, None, None]:
    """FastAPI Dependency for database session injection."""
    initialize_database()
    assert _SessionLocal is not None
    db = _SessionLocal()
    try:
        yield db
    finally:
        db.close()

