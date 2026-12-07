"""Health check endpoint for LogiPredict AI Backend."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter
from sqlalchemy import func, select

from backend.app.ai import llm
from backend.app.ai.knowledge_base import get_knowledge_base
from backend.app.core import config
from backend.app.core.database import initialize_database
from backend.app.models.db_models import ShipmentFeature
from backend.app.services.prediction_service import get_model

router = APIRouter(prefix="/health", tags=["System Health"])


def _database_status() -> Dict[str, Any]:
    try:
        engine = initialize_database()
        with engine.connect() as conn:
            shipments = conn.execute(select(func.count()).select_from(ShipmentFeature)).scalar_one()
        return {
            "status": "connected",
            "engine": engine.dialect.name,
            "host": engine.url.host,
            "port": engine.url.port,
            "name": "logipredict_local.db" if engine.dialect.name == "sqlite" else engine.url.database,
            "shipments": shipments,
        }
    except Exception as e:
        return {"status": f"error: {type(e).__name__}", "engine": None, "host": None, "port": None, "name": None, "shipments": 0}


@router.get("", response_model=Dict[str, Any])
def check_health() -> Dict[str, Any]:
    """Report the database, model, LLM and knowledge base actually in use."""
    database = _database_status()
    try:
        get_model()
        model_status = "loaded"
    except Exception as e:
        model_status = f"error: {type(e).__name__}"

    healthy = database["status"] == "connected" and database["shipments"] > 0 and model_status == "loaded"
    return {
        "status": "healthy" if healthy else "degraded",
        "app_name": config.APP_NAME,
        "version": config.APP_VERSION,
        "database": database,
        "model": {
            "status": model_status,
            "champion": "CatBoost Champion (Phase 3.2)",
            "iterations": 150,
            "depth": 7,
            "test_roc_auc": 0.7790,
        },
        "copilot": llm.describe(),
        "knowledge_base": get_knowledge_base().status(),
    }
