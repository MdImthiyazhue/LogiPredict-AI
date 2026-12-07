"""Pydantic schemas for dashboard, historical analytics, and model performance."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel


class DashboardSummary(BaseModel):
    """High-level operational metrics and KPIs."""
    total_shipments: int
    total_delayed: int
    total_ontime: int
    historical_late_rate_pct: float
    total_revenue_usd: float
    average_order_value_usd: float
    average_profit_margin_pct: float
    shipping_mode_distribution: Dict[str, int]
    risk_category_distribution: Dict[str, int]
    value_at_risk_usd: float
    market_distribution: Dict[str, int]
    recent_shipments: List[Dict[str, Any]]
    dataset_scope_note: str = (
        "Dataset Source: DataCo Supply Chain historical dataset (62,894 consolidated orders). "
        "Statistics represent historical benchmark data, not live telemetry."
    )


class TrendDataPoint(BaseModel):
    """Temporal volume and delay rate aggregation."""
    period: str
    year: int
    month: int
    total_orders: int
    late_orders: int
    delay_rate_pct: float
    revenue_usd: float


class ModeMetric(BaseModel):
    """Granular analytics for a specific shipping fulfillment tier."""
    shipping_mode: str
    scheduled_days: int
    total_orders: int
    late_orders: int
    delay_rate_pct: float
    share_pct: float
    average_order_value: float
    within_subgroup_auc: Optional[float]
    audit_notes: str


class MarketMetric(BaseModel):
    """Geographic market level metrics."""
    market: str
    total_orders: int
    late_orders: int
    delay_rate_pct: float
    total_revenue_usd: float
    share_pct: float


class SegmentMetric(BaseModel):
    """Customer demographic tier metrics."""
    customer_segment: str
    total_orders: int
    late_orders: int
    delay_rate_pct: float
    total_revenue_usd: float
    share_pct: float


class ModelPerformanceReport(BaseModel):
    """Transparent model governance and validation report."""
    model_name: str
    algorithm: str
    status: str
    test_metrics: Dict[str, Any]
    subgroup_metrics: List[Dict[str, Any]]
    confusion_matrix: Dict[str, Any]
    roc_curve_points: List[Dict[str, float]]
    pr_curve_points: List[Dict[str, float]]
    calibration_curve_points: List[Dict[str, float]]
    key_audit_findings: List[str]

