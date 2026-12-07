"""Read-only execution of SQL written by the language model.

A query has to pass static checks (one SELECT, known tables, known functions) and then runs
on a connection the database itself keeps read-only, with a time limit and a row limit.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from typing import Any, List

import sqlglot
from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlglot import exp

ALLOWED_TABLES = frozenset({"shipments_features", "shipment_scores"})
MAX_ROWS = 50
TIMEOUT_SECONDS = 5

# Functions sqlglot does not model are rejected unless listed. This is what blocks calls such
# as pg_read_file, pg_sleep, dblink or load_extension.
ALLOWED_UNKNOWN_FUNCTIONS = frozenset({"strftime", "printf", "total", "date_part", "julianday", "percentile_cont"})

_FORBIDDEN = (
    exp.Insert, exp.Update, exp.Delete, exp.Merge, exp.Create, exp.Drop, exp.Alter, exp.Command,
    exp.Into, exp.Pragma, exp.Set, exp.Transaction, exp.Commit, exp.Rollback, exp.Lock, exp.Copy, exp.Attach, exp.Detach,
)


class UnsafeQueryError(ValueError):
    """The query is not allowed. The message is written for the model so that it can retry."""


@dataclass(frozen=True)
class QueryResult:
    columns: List[str]
    rows: List[tuple[Any, ...]]
    truncated: bool


def validate(sql: str, dialect: str) -> str:
    """Return the normalised query, or raise UnsafeQueryError."""
    try:
        statements = [s for s in sqlglot.parse(sql, read=dialect) if s is not None]
    except sqlglot.errors.SqlglotError as err:
        raise UnsafeQueryError(f"The SQL could not be parsed: {str(err).splitlines()[0]}") from err
    if len(statements) != 1:
        raise UnsafeQueryError("Send exactly one SELECT statement.")

    tree = statements[0]
    if not isinstance(tree, exp.Query):
        raise UnsafeQueryError("Only SELECT statements are allowed.")
    if next(tree.find_all(*_FORBIDDEN), None) is not None:
        raise UnsafeQueryError("Only read-only SELECT statements are allowed.")

    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    if any(name.startswith(("pg_", "sqlite_", "information_schema")) for name in cte_names):
        raise UnsafeQueryError("Use a different name for the common table expression.")
    for table in tree.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier) or table.db or table.catalog:
            raise UnsafeQueryError("Table functions and schema-qualified tables are not allowed.")
        if table.name.lower() not in ALLOWED_TABLES | cte_names:
            raise UnsafeQueryError(f"Unknown table '{table.name}'. Available tables: {', '.join(sorted(ALLOWED_TABLES))}.")
    for func in tree.find_all(exp.Anonymous):
        if str(func.this).lower() not in ALLOWED_UNKNOWN_FUNCTIONS:
            raise UnsafeQueryError(f"The function '{func.this}' is not allowed.")
    return tree.sql(dialect=dialect)


def _run_sqlite(engine: Engine, sql: str) -> QueryResult:
    path = str(engine.url.database).replace("\\", "/").replace("?", "%3f").replace("#", "%23")
    prefix = "file:/" if ":" in path[:3] else "file:"
    conn = sqlite3.connect(f"{prefix}{path}?mode=ro", uri=True)
    try:
        conn.execute("PRAGMA query_only = ON")
        deadline = time.monotonic() + TIMEOUT_SECONDS
        conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
        cursor = conn.execute(sql)
        rows = cursor.fetchmany(MAX_ROWS + 1)
        columns = [c[0] for c in cursor.description]
    finally:
        conn.close()
    return QueryResult(columns, rows[:MAX_ROWS], len(rows) > MAX_ROWS)


def _run_server(engine: Engine, sql: str) -> QueryResult:
    with engine.connect() as conn:
        conn.execute(text("SET TRANSACTION READ ONLY"))
        conn.execute(text(f"SET LOCAL statement_timeout = {TIMEOUT_SECONDS * 1000}"))
        # Without parameters the driver leaves % characters in LIKE patterns alone.
        result = conn.execution_options(no_parameters=True).exec_driver_sql(sql)
        rows = [tuple(r) for r in result.fetchmany(MAX_ROWS + 1)]
        columns = list(result.keys())
        conn.rollback()
    return QueryResult(columns, rows[:MAX_ROWS], len(rows) > MAX_ROWS)


def run_readonly(engine: Engine, sql: str) -> tuple[str, QueryResult]:
    """Validate and execute a query. Returns the executed SQL and its result."""
    dialect = "sqlite" if engine.dialect.name == "sqlite" else "postgres"
    safe_sql = validate(sql, dialect)
    try:
        result = _run_sqlite(engine, safe_sql) if dialect == "sqlite" else _run_server(engine, safe_sql)
    except Exception as err:
        message = str(getattr(err, "orig", err)).splitlines()[0]
        if message == "interrupted" or "statement timeout" in message:
            message = f"it took longer than {TIMEOUT_SECONDS} seconds"
        raise UnsafeQueryError(f"The query failed: {message}") from err
    return safe_sql, result
