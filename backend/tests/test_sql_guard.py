"""The model may only read the two shipment tables."""

from __future__ import annotations

import pytest

from backend.app.ai import sql_guard
from backend.app.ai.sql_guard import UnsafeQueryError, run_readonly, validate
from backend.app.core.database import initialize_database


@pytest.mark.parametrize("dialect", ["sqlite", "postgres"])
@pytest.mark.parametrize(
    "sql",
    [
        "SELECT count(*) FROM shipments_features",
        "SELECT market, AVG(late_delivery_risk) FROM shipments_features GROUP BY 1 HAVING count(*) > 5 ORDER BY 2 DESC LIMIT 3",
        "WITH t AS (SELECT * FROM shipment_scores WHERE predicted_probability > 0.9) SELECT count(*) FROM t",
        "SELECT f.order_id FROM shipments_features f JOIN shipment_scores s ON s.order_id = f.order_id WHERE order_city LIKE 'Par%'",
        "SELECT 1 AS a FROM shipment_scores UNION ALL SELECT 2 FROM shipment_scores",
        "SELECT order_id FROM shipments_features;",
    ],
)
def test_reads_are_allowed(sql: str, dialect: str):
    assert validate(sql, dialect)


@pytest.mark.parametrize("dialect", ["sqlite", "postgres"])
@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM shipments_features",
        "UPDATE shipments_features SET late_delivery_risk = 0",
        "DROP TABLE shipment_scores",
        "SELECT 1 FROM shipment_scores; DROP TABLE shipment_scores",
        "INSERT INTO shipment_scores SELECT * FROM shipment_scores",
        "SELECT * INTO copied FROM shipment_scores",
        "SELECT * FROM predictions_history",
        "SELECT * FROM sqlite_master",
        "SELECT * FROM pg_catalog.pg_shadow",
        "SELECT * FROM information_schema.tables",
        "WITH pg_shadow AS (SELECT * FROM pg_shadow) SELECT * FROM pg_shadow",
        "WITH x AS (DELETE FROM shipment_scores RETURNING *) SELECT * FROM x",
        "SELECT order_id FROM shipment_scores WHERE order_id IN (SELECT id FROM predictions_history)",
        "SELECT pg_read_file('/etc/passwd')",
        "SELECT pg_sleep(60)",
        "SELECT load_extension('evil')",
        "SELECT * FROM pg_ls_dir('.')",
        "SELECT * FROM shipment_scores FOR UPDATE",
        "PRAGMA table_info(shipment_scores)",
        "ATTACH DATABASE 'x.db' AS x",
        "COPY shipment_scores TO '/tmp/out'",
        "this is not sql",
        "",
    ],
)
def test_everything_else_is_rejected(sql: str, dialect: str):
    with pytest.raises(UnsafeQueryError):
        validate(sql, dialect)


def test_results_are_limited():
    _, result = run_readonly(initialize_database(), "SELECT order_id FROM shipments_features")
    assert len(result.rows) == sql_guard.MAX_ROWS and result.truncated


def test_connection_is_read_only_even_without_validation(monkeypatch):
    monkeypatch.setattr(sql_guard, "validate", lambda sql, dialect: sql)
    with pytest.raises(UnsafeQueryError, match="readonly|read-only|query_only"):
        run_readonly(initialize_database(), "DELETE FROM shipment_scores")


def test_slow_queries_are_stopped(monkeypatch):
    monkeypatch.setattr(sql_guard, "TIMEOUT_SECONDS", 0.2)
    with pytest.raises(UnsafeQueryError, match="longer than"):
        run_readonly(initialize_database(), "SELECT count(*) FROM shipments_features a, shipments_features b")


def test_database_errors_are_reported_to_the_model():
    with pytest.raises(UnsafeQueryError, match="no such column"):
        run_readonly(initialize_database(), "SELECT nonsense FROM shipments_features")
