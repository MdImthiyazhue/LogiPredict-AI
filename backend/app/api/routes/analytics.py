"""Analytics and historical trends routes for LogiPredict AI."""

from __future__ import annotations

from typing import List
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.app.core.database import get_db
from backend.app.schemas.analytics import (
    DashboardSummary,
    MarketMetric,
    ModeMetric,
    SegmentMetric,
    TrendDataPoint,
)
from backend.app.services.analytics_service import (
    get_dashboard_summary,
    get_market_analytics,
    get_shipping_mode_analytics,
    get_segment_analytics,
    get_trend_analytics,
)

router = APIRouter(prefix="/analytics", tags=["Analytics"])


@router.get("/overview", response_model=DashboardSummary)
def read_analytics_overview(db: Session = Depends(get_db)) -> DashboardSummary:
    """Retrieve high-level operational metrics overview."""
    return get_dashboard_summary(db)


@router.get("/trends", response_model=List[TrendDataPoint])
def read_trend_analytics(db: Session = Depends(get_db)) -> List[TrendDataPoint]:
    """Retrieve monthly chronological volume and delay rate time series."""
    return get_trend_analytics(db)


@router.get("/shipping-modes", response_model=List[ModeMetric])
def read_shipping_mode_analytics(db: Session = Depends(get_db)) -> List[ModeMetric]:
    """Retrieve granular shipping mode performance with Phase 3.4 integrity audit metrics."""
    return get_shipping_mode_analytics(db)


@router.get("/markets", response_model=List[MarketMetric])
def read_market_analytics(db: Session = Depends(get_db)) -> List[MarketMetric]:
    """Retrieve performance grouped by destination geographic market."""
    return get_market_analytics(db)


@router.get("/segments", response_model=List[SegmentMetric])
def read_segment_analytics(db: Session = Depends(get_db)) -> List[SegmentMetric]:
    """Retrieve performance grouped by customer tier."""
    return get_segment_analytics(db)

