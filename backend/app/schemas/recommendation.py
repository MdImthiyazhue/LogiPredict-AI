"""Pydantic schemas for operational recommendations."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class RecommendationItem(BaseModel):
    """An individual actionable logistics decision-support recommendation."""

    id: str = Field(..., description="Unique recommendation identifier")
    priority: str = Field(..., description="Priority tier: Critical, High, Preventive, General")
    title: str = Field(..., description="Clear operational recommendation title")
    category: str = Field(..., description="Category: Shipping Method, SLA Alignment, Market Risk, Cutoff Compliance")
    shipment_id: Optional[int] = Field(None, description="Associated order/shipment ID if shipment-specific")
    evidence: str = Field(..., description="Factual empirical evidence from benchmark or database")
    suggested_action: str = Field(..., description="Actionable human intervention recommendation")
    impact_scope: str = Field(..., description="Expected operational scope: Single Order, Lane, Policy")
    details: Optional[Dict[str, Any]] = Field(default_factory=dict)


class RecommendationsResponse(BaseModel):
    """Collection of operational recommendations with summary metrics."""

    total_recommendations: int
    critical_count: int
    high_count: int
    preventive_count: int
    general_count: int
    recommendations: List[RecommendationItem]
    disclaimer: str = (
        "Recommendations are statistical decision-support suggestions based on pre-dispatch attributes and historical "
        "benchmark patterns. LogiPredict AI does not stream live carrier GPS or guarantee delay elimination."
    )

