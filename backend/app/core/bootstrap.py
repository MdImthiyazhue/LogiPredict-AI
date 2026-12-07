"""First-run data loading.

Creates the shipment tables, loads the engineered order-level dataset when the table is
empty, and scores every order with the champion model so that risk tiers shown in the app
are model output rather than estimates.
"""

from __future__ import annotations

import logging
import time

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.engine import Engine

from backend.app.core import config

logger = logging.getLogger("logipredict.backend.bootstrap")

SPLITS = ("train", "validation", "test")
# SQLite allows a limited number of bound parameters per statement.
_INSERT_CHUNK = 2_000


def _insert(conn, table, df: pd.DataFrame) -> None:
    for start in range(0, len(df), _INSERT_CHUNK):
        conn.execute(table.insert(), df.iloc[start:start + _INSERT_CHUNK].to_dict("records"))


def load_feature_dataset() -> pd.DataFrame:
    """Return the full order-level feature dataset from the three chronological splits."""
    paths = [config.DATA_DIR / "features" / f"{name}.csv" for name in SPLITS]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Shipment database is empty and the feature files are missing: "
            f"{', '.join(missing)}. Run `python -m src.pipeline` to generate them."
        )
    df = pd.concat([pd.read_csv(p, dtype={"customer_zipcode": str}) for p in paths], ignore_index=True)
    df["order_date"] = pd.to_datetime(df["order_date"])
    return df


def score_shipments(df: pd.DataFrame) -> pd.DataFrame:
    """Score a frame of shipments with the champion model in one vectorised pass."""
    from backend.app.services.prediction_service import classify_risk, get_model
    from src.models.logistic_regression import ALL_PREDICTORS, CATEGORICAL_FEATURES, NUMERICAL_FEATURES

    features = df[ALL_PREDICTORS].copy()
    for col in CATEGORICAL_FEATURES:
        features[col] = features[col].astype(str)
    for col in NUMERICAL_FEATURES:
        features[col] = pd.to_numeric(features[col], errors="coerce").fillna(0.0)

    probabilities = get_model().predict_proba(features)[:, 1]
    return pd.DataFrame({
        "order_id": df["order_id"].astype(int).to_numpy(),
        "predicted_probability": probabilities.round(4).astype(float),
        "risk_category": [classify_risk(float(p)) for p in probabilities],
    })


def ensure_shipment_data(engine: Engine) -> None:
    """Load shipments and model scores if they are not in the database yet."""
    from backend.app.models.db_models import ShipmentFeature, ShipmentScore

    shipments, scores = ShipmentFeature.__table__, ShipmentScore.__table__
    ShipmentFeature.metadata.create_all(engine, tables=[shipments, scores])

    with engine.connect() as conn:
        shipment_count = conn.execute(select(func.count()).select_from(shipments)).scalar_one()
        score_count = conn.execute(select(func.count()).select_from(scores)).scalar_one()

    if shipment_count == 0:
        started = time.perf_counter()
        df = load_feature_dataset()
        columns = [c.name for c in shipments.columns if c.name in df.columns]
        frame = df[columns].astype(object).where(df[columns].notna(), None)
        frame["order_date"] = [ts.to_pydatetime() for ts in df["order_date"]]
        with engine.begin() as conn:
            _insert(conn, shipments, frame)
        shipment_count = len(frame)
        logger.info("Loaded %s shipments in %.1fs.", f"{shipment_count:,}", time.perf_counter() - started)

    if score_count != shipment_count:
        started = time.perf_counter()
        with engine.begin() as conn:
            df = pd.read_sql(select(shipments), conn)
            scored = score_shipments(df)
            conn.execute(scores.delete())
            _insert(conn, scores, scored)
        logger.info("Scored %s shipments in %.1fs.", f"{len(scored):,}", time.perf_counter() - started)
