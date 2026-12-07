"""Dashboard summary route for LogiPredict AI."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.app.core.database import get_db
from backend.app.schemas.analytics import DashboardSummary
from backend.app.services.analytics_service import get_dashboard_summary

router = APIRouter(prefix="/dashboard", tags=["Dashboard"])


@router.get("/summary", response_model=DashboardSummary)
def read_dashboard_summary(db: Session = Depends(get_db)) -> DashboardSummary:
    """Retrieve operational KPIs, distributions, and recent shipments from database."""
    return get_dashboard_summary(db)

