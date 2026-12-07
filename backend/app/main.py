"""FastAPI application entrypoint for LogiPredict AI Backend."""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from typing import AsyncGenerator, Dict

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from backend.app.api.routes import (
    analytics,
    copilot,
    dashboard,
    health,
    knowledge,
    model,
    predictions,
    recommendations,
    shipments,
)
from backend.app.ai.knowledge_base import warm_up_knowledge_base
from backend.app.core import config
from backend.app.core.database import initialize_database
from backend.app.services.prediction_service import get_model

# Configure structured logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("logipredict.backend")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Startup and shutdown lifecycle handler."""
    logger.info("Initializing LogiPredict AI Backend Services...")
    # Initialize database
    try:
        initialize_database()
        logger.info("Database initialized successfully.")
    except Exception as e:
        logger.error("Database initialization failed: %s", e)

    # Preload CatBoost champion model into memory
    try:
        get_model()
        logger.info("CatBoost champion model preloaded successfully.")
    except Exception as e:
        logger.error("CatBoost model preload failed: %s", e)

    # Index the knowledge base in the background so the API is reachable immediately
    threading.Thread(target=warm_up_knowledge_base, name="kb-index", daemon=True).start()

    yield

    logger.info("Shutting down LogiPredict AI Backend Services.")


app = FastAPI(
    title=config.APP_NAME,
    version=config.APP_VERSION,
    description=config.APP_DESCRIPTION,
    lifespan=lifespan,
)

# Configure Cross-Origin Resource Sharing (CORS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API routers under /api namespace
app.include_router(health.router, prefix="/api")
app.include_router(dashboard.router, prefix="/api")
app.include_router(analytics.router, prefix="/api")
app.include_router(shipments.router, prefix="/api")
app.include_router(recommendations.router, prefix="/api")
app.include_router(predictions.router, prefix="/api")
app.include_router(model.router, prefix="/api")
app.include_router(copilot.router, prefix="/api")
app.include_router(knowledge.router, prefix="/api")


@app.exception_handler(SQLAlchemyError)
async def database_error_handler(request: Request, exc: SQLAlchemyError) -> JSONResponse:
    """Report database failures instead of letting pages render placeholder numbers."""
    logger.error("Database error on %s: %s", request.url.path, exc)
    return JSONResponse(status_code=503, content={"detail": "The shipment database is unavailable. Check the backend log."})


@app.get("/")
def root() -> Dict[str, str]:
    """Root endpoint verifying API availability."""
    return {
        "app": config.APP_NAME,
        "version": config.APP_VERSION,
        "tagline": "Predict Risk. Understand Delays. Make Smarter Decisions.",
        "docs_url": "/docs",
        "health_url": "/api/health",
    }

