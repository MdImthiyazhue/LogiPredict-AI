"""Operational recommendations route for logistics decision support."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from backend.app.core.database import get_db
from backend.app.schemas.recommendation import RecommendationsResponse
from backend.app.services.recommendation_service import get_operational_recommendations

router = APIRouter(prefix="/recommendations", tags=["Operational Recommendations"])


@router.get("", response_model=RecommendationsResponse)
def read_recommendations(
    limit: int = Query(25, ge=1, le=100),
    db: Session = Depends(get_db),
) -> RecommendationsResponse:
    """Retrieve prioritized operational recommendations grounded in database orders and empirical audit findings."""
    return get_operational_recommendations(db, limit=limit)

