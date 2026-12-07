"""Analytics, aggregations, and model performance reporting service."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional
import pandas as pd
from sqlalchemy import func, text
from sqlalchemy.orm import Session

from backend.app.core import config
from backend.app.models.db_models import ShipmentFeature, ShipmentScore
from backend.app.schemas.analytics import (
    DashboardSummary,
    MarketMetric,
    ModeMetric,
    ModelPerformanceReport,
    SegmentMetric,
    TrendDataPoint,
)

RISK_TIERS = ("Low Risk", "Moderate Risk", "High Risk", "Critical Risk")

logger = logging.getLogger("logipredict.backend.analytics_service")

# Static reference metadata from Phase 3.3 and Phase 3.4 audit
PHASE_3_4_SUBGROUP_AUDIT: Dict[str, Dict[str, Any]] = {
    "Same Day": {
        "scheduled_days": 0,
        "within_subgroup_auc": 1.0000,
        "notes": "100% accuracy driven by deterministic 12:00 PM cutoff rule in benchmark data. Not live logistics telemetry.",
    },
    "First Class": {
        "scheduled_days": 1,
        "within_subgroup_auc": None,
        "notes": "Degenerate class space: 100% delay prevalence because scheduled=1 and real=2 for all completed shipments. Specificity and AUC undefined.",
    },
    "Second Class": {
        "scheduled_days": 2,
        "within_subgroup_auc": 0.5138,
        "notes": "Compressed 2-day SLA with ~80% delay rate. Within-group ROC-AUC of 0.5138 reflects near-zero delay discrimination.",
    },
    "Standard Class": {
        "scheduled_days": 4,
        "within_subgroup_auc": 0.5045,
        "notes": "Generous 4-day SLA with ~40% delay rate. Actual transit days is uniform random {2,3,4,5,6}; within-group AUC is 0.5045 (random guessing).",
    },
}


def get_dashboard_summary(db: Session) -> DashboardSummary:
    """Compute high-level operational KPIs and distributions from database."""
    # Aggregate totals
    row = db.query(
        func.count(ShipmentFeature.order_id).label("total_shipments"),
        func.sum(ShipmentFeature.late_delivery_risk).label("total_delayed"),
        func.sum(ShipmentFeature.order_total_value).label("total_revenue"),
        func.avg(ShipmentFeature.order_total_value).label("avg_order_value"),
        func.avg(ShipmentFeature.order_profit_margin).label("avg_margin"),
    ).one()

    total_shipments = int(row.total_shipments or 0)
    total_delayed = int(row.total_delayed or 0)
    total_ontime = max(0, total_shipments - total_delayed)
    late_rate = round((total_delayed / total_shipments) * 100, 2) if total_shipments > 0 else 0.0

    total_rev = round(float(row.total_revenue or 0.0), 2)
    avg_aov = round(float(row.avg_order_value or 0.0), 2)
    avg_margin = round(float(row.avg_margin or 0.0) * 100, 2)

    # Shipping mode counts
    mode_counts = dict(
        db.query(ShipmentFeature.shipping_mode, func.count(ShipmentFeature.order_id))
        .group_by(ShipmentFeature.shipping_mode)
        .all()
    )

    # Market counts
    market_counts = dict(
        db.query(ShipmentFeature.market, func.count(ShipmentFeature.order_id))
        .group_by(ShipmentFeature.market)
        .all()
    )

    # Risk tiers from the champion model's stored score for each order
    risk_rows = (
        db.query(
            ShipmentScore.risk_category,
            func.count(ShipmentScore.order_id),
            func.sum(ShipmentFeature.order_total_value),
        )
        .join(ShipmentFeature, ShipmentFeature.order_id == ShipmentScore.order_id)
        .group_by(ShipmentScore.risk_category)
        .all()
    )
    risk_dist = {tier: 0 for tier in RISK_TIERS}
    risk_dist.update({tier: count for tier, count, _ in risk_rows})
    value_at_risk = sum(
        float(value or 0.0) for tier, _, value in risk_rows if tier in ("High Risk", "Critical Risk")
    )

    # 5 most recent shipments
    recents = (
        db.query(ShipmentFeature)
        .order_by(ShipmentFeature.order_date.desc())
        .limit(5)
        .all()
    )
    recent_shipments_list = [
        {
            "order_id": s.order_id,
            "order_date": s.order_date.isoformat() if s.order_date else None,
            "shipping_mode": s.shipping_mode,
            "market": s.market,
            "order_total_value": float(s.order_total_value or 0.0),
            "late_delivery_risk": s.late_delivery_risk,
            "customer_segment": s.customer_segment,
        }
        for s in recents
    ]

    return DashboardSummary(
        total_shipments=total_shipments,
        total_delayed=total_delayed,
        total_ontime=total_ontime,
        historical_late_rate_pct=late_rate,
        total_revenue_usd=total_rev,
        average_order_value_usd=avg_aov,
        average_profit_margin_pct=avg_margin,
        shipping_mode_distribution=mode_counts,
        risk_category_distribution=risk_dist,
        value_at_risk_usd=round(value_at_risk, 2),
        market_distribution=market_counts,
        recent_shipments=recent_shipments_list,
    )


def get_trend_analytics(db: Session) -> List[TrendDataPoint]:
    """Retrieve monthly chronological volume and delay rate time series."""
    results = (
        db.query(
            ShipmentFeature.order_year,
            ShipmentFeature.order_month,
            func.count(ShipmentFeature.order_id).label("total_orders"),
            func.sum(ShipmentFeature.late_delivery_risk).label("late_orders"),
            func.sum(ShipmentFeature.order_total_value).label("revenue"),
        )
        .group_by(ShipmentFeature.order_year, ShipmentFeature.order_month)
        .order_by(ShipmentFeature.order_year, ShipmentFeature.order_month)
        .all()
    )

    trends: List[TrendDataPoint] = []
    for r in results:
        if not r.order_year or not r.order_month:
            continue
        tot = int(r.total_orders or 0)
        late = int(r.late_orders or 0)
        rate = round((late / tot) * 100, 2) if tot > 0 else 0.0
        rev = round(float(r.revenue or 0.0), 2)
        period = f"{int(r.order_year)}-{int(r.order_month):02d}"

        trends.append(
            TrendDataPoint(
                period=period,
                year=int(r.order_year),
                month=int(r.order_month),
                total_orders=tot,
                late_orders=late,
                delay_rate_pct=rate,
                revenue_usd=rev,
            )
        )
    return trends


def get_shipping_mode_analytics(db: Session) -> List[ModeMetric]:
    """Retrieve granular shipping mode performance with Phase 3.4 integrity audit metrics."""
    total_orders_all = db.query(func.count(ShipmentFeature.order_id)).scalar() or 1

    results = (
        db.query(
            ShipmentFeature.shipping_mode,
            func.count(ShipmentFeature.order_id).label("total_orders"),
            func.sum(ShipmentFeature.late_delivery_risk).label("late_orders"),
            func.avg(ShipmentFeature.order_total_value).label("avg_value"),
        )
        .group_by(ShipmentFeature.shipping_mode)
        .all()
    )

    mode_metrics: List[ModeMetric] = []
    for r in results:
        mode = str(r.shipping_mode)
        tot = int(r.total_orders or 0)
        late = int(r.late_orders or 0)
        rate = round((late / tot) * 100, 2) if tot > 0 else 0.0
        share = round((tot / total_orders_all) * 100, 2)
        aov = round(float(r.avg_value or 0.0), 2)

        audit_info = PHASE_3_4_SUBGROUP_AUDIT.get(mode, {
            "scheduled_days": 4,
            "within_subgroup_auc": None,
            "notes": "Standard mode",
        })

        mode_metrics.append(
            ModeMetric(
                shipping_mode=mode,
                scheduled_days=audit_info["scheduled_days"],
                total_orders=tot,
                late_orders=late,
                delay_rate_pct=rate,
                share_pct=share,
                average_order_value=aov,
                within_subgroup_auc=audit_info["within_subgroup_auc"],
                audit_notes=audit_info["notes"],
            )
        )

    # Sort by volume descending
    mode_metrics.sort(key=lambda x: x.total_orders, reverse=True)
    return mode_metrics


def get_market_analytics(db: Session) -> List[MarketMetric]:
    """Retrieve performance grouped by destination geographic market."""
    total_orders_all = db.query(func.count(ShipmentFeature.order_id)).scalar() or 1

    results = (
        db.query(
            ShipmentFeature.market,
            func.count(ShipmentFeature.order_id).label("total_orders"),
            func.sum(ShipmentFeature.late_delivery_risk).label("late_orders"),
            func.sum(ShipmentFeature.order_total_value).label("total_revenue"),
        )
        .group_by(ShipmentFeature.market)
        .all()
    )

    metrics: List[MarketMetric] = []
    for r in results:
        m = str(r.market or "Unknown")
        tot = int(r.total_orders or 0)
        late = int(r.late_orders or 0)
        rate = round((late / tot) * 100, 2) if tot > 0 else 0.0
        rev = round(float(r.total_revenue or 0.0), 2)
        share = round((tot / total_orders_all) * 100, 2)

        metrics.append(
            MarketMetric(
                market=m,
                total_orders=tot,
                late_orders=late,
                delay_rate_pct=rate,
                total_revenue_usd=rev,
                share_pct=share,
            )
        )
    metrics.sort(key=lambda x: x.total_orders, reverse=True)
    return metrics


def get_segment_analytics(db: Session) -> List[SegmentMetric]:
    """Retrieve performance grouped by customer tier (Consumer, Corporate, Home Office)."""
    total_orders_all = db.query(func.count(ShipmentFeature.order_id)).scalar() or 1

    results = (
        db.query(
            ShipmentFeature.customer_segment,
            func.count(ShipmentFeature.order_id).label("total_orders"),
            func.sum(ShipmentFeature.late_delivery_risk).label("late_orders"),
            func.sum(ShipmentFeature.order_total_value).label("total_revenue"),
        )
        .group_by(ShipmentFeature.customer_segment)
        .all()
    )

    metrics: List[SegmentMetric] = []
    for r in results:
        seg = str(r.customer_segment or "Unknown")
        tot = int(r.total_orders or 0)
        late = int(r.late_orders or 0)
        rate = round((late / tot) * 100, 2) if tot > 0 else 0.0
        rev = round(float(r.total_revenue or 0.0), 2)
        share = round((tot / total_orders_all) * 100, 2)

        metrics.append(
            SegmentMetric(
                customer_segment=seg,
                total_orders=tot,
                late_orders=late,
                delay_rate_pct=rate,
                total_revenue_usd=rev,
                share_pct=share,
            )
        )
    metrics.sort(key=lambda x: x.total_orders, reverse=True)
    return metrics


def get_model_performance_report() -> ModelPerformanceReport:
    """Return frozen Phase 3.3 test evaluation metrics and Phase 3.4 integrity audit disclosures."""
    # Test metrics from phase_3_3_test_metrics.csv
    test_metrics = {
        "catboost_50": {
            "threshold": 0.50,
            "roc_auc": 0.7790,
            "pr_auc": 0.8605,
            "accuracy": 0.7264,
            "precision": 0.8984,
            "recall": 0.5915,
            "f1_score": 0.7134,
            "balanced_accuracy": 0.7504,
            "brier_score": 0.1735,
            "false_positive_rate": 0.0907,
            "false_negative_rate": 0.4085,
            "latency_ms_per_1k": 4.40,
        },
        "catboost_42": {
            "threshold": 0.42,
            "roc_auc": 0.7790,
            "pr_auc": 0.8605,
            "accuracy": 0.7122,
            "precision": 0.8206,
            "recall": 0.6400,
            "f1_score": 0.7191,
            "balanced_accuracy": 0.7251,
            "brier_score": 0.1735,
            "false_positive_rate": 0.1899,
            "false_negative_rate": 0.3600,
            "latency_ms_per_1k": 4.40,
        },
        "baseline_logistic_regression": {
            "threshold": 0.50,
            "roc_auc": 0.7596,
            "pr_auc": 0.8454,
            "accuracy": 0.7127,
            "precision": 0.8623,
            "recall": 0.5960,  # Slightly higher than CatBoost (+34 delays captured)
            "f1_score": 0.7049,
            "brier_score": 0.1867,
            "false_positive_rate": 0.1291,
        },
    }

    subgroup_metrics = [
        {"dimension": "Shipping Mode", "value": "Same Day", "sample_size": 731, "prevalence_pct": 53.90, "accuracy": 1.0000, "precision": 1.0000, "recall": 1.0000, "roc_auc": 1.0000, "brier": 0.0015},
        {"dimension": "Shipping Mode", "value": "First Class", "sample_size": 1973, "prevalence_pct": 100.00, "accuracy": 1.0000, "precision": 1.0000, "recall": 1.0000, "roc_auc": None, "brier": 0.0000},
        {"dimension": "Shipping Mode", "value": "Second Class", "sample_size": 2586, "prevalence_pct": 80.55, "accuracy": 0.8055, "precision": 0.8055, "recall": 1.0000, "roc_auc": 0.5138, "brier": 0.1569},
        {"dimension": "Shipping Mode", "value": "Standard Class (T=0.50)", "sample_size": 7778, "prevalence_pct": 39.51, "accuracy": 0.6049, "precision": 0.0000, "recall": 0.0000, "roc_auc": 0.5045, "brier": 0.2393},
        {"dimension": "Shipping Mode", "value": "Standard Class (T=0.42)", "sample_size": 7778, "prevalence_pct": 39.51, "accuracy": 0.5811, "precision": 0.3989, "recall": 0.1188, "roc_auc": 0.5045, "brier": 0.2393},
    ]

    confusion_matrix = {
        "catboost_50": {"tn": 5042, "fp": 503, "fn": 3073, "tp": 4450, "total": 13068},
        "catboost_42": {"tn": 4492, "fp": 1053, "fn": 2708, "tp": 4815, "total": 13068},
        "baseline_50": {"tn": 4829, "fp": 716, "fn": 3039, "tp": 4484, "total": 13068},
    }

    # Approximate curve shapes for the UI. Only the two marked operating points are measured.
    roc_points = [
        {"fpr": 0.0, "tpr": 0.0},
        {"fpr": 0.02, "tpr": 0.26},
        {"fpr": 0.05, "tpr": 0.51},
        {"fpr": 0.0907, "tpr": 0.5915},  # Operating point T=0.50
        {"fpr": 0.1899, "tpr": 0.6400},  # Operating point T=0.42
        {"fpr": 0.30, "tpr": 0.76},
        {"fpr": 0.50, "tpr": 0.88},
        {"fpr": 0.80, "tpr": 0.96},
        {"fpr": 1.0, "tpr": 1.0},
    ]

    pr_points = [
        {"recall": 0.0, "precision": 1.0},
        {"recall": 0.26, "precision": 0.98},
        {"recall": 0.51, "precision": 0.93},
        {"recall": 0.5915, "precision": 0.8984},  # T=0.50
        {"recall": 0.6400, "precision": 0.8206},  # T=0.42
        {"recall": 0.75, "precision": 0.72},
        {"recall": 0.88, "precision": 0.65},
        {"recall": 1.0, "precision": 0.5757},  # Base prevalence
    ]

    calibration_points = [
        {"mean_predicted_value": 0.038, "fraction_of_positives": 0.000},
        {"mean_predicted_value": 0.401, "fraction_of_positives": 0.395},
        {"mean_predicted_value": 0.797, "fraction_of_positives": 0.805},
        {"mean_predicted_value": 0.974, "fraction_of_positives": 0.998},
    ]

    key_findings = [
        "Aggregate ROC-AUC of 0.7790 is primarily an inter-subgroup sorting phenomenon driven by base delay rate differences between shipping modes.",
        "Same Day 100% precision/recall is mathematically driven by the synthetic 12:00 PM cutoff in the benchmark dataset (orders placed before noon have 0 transit days; orders placed after noon have 1 transit day).",
        "First Class shipments are 100% late because scheduled duration is 1 day while completed shipments always took 2 days. The negative class is empty (N0 = 0), making Specificity and ROC-AUC undefined.",
        "Standard Class (~60% of volume) delay duration is synthetically generated from a uniform discrete distribution {2,3,4,5,6}. Within Standard Class, the model exhibits an ROC-AUC of 0.5045 (random guessing).",
        "At threshold 0.50, Standard Class recall is 0.0% because maximum predicted probability is 0.4683. Lowering threshold to 0.42 activates Standard Class predictions (11.88% recall, 39.89% precision).",
        "Logistic Regression achieved slightly higher test recall at T=0.50 (59.60% vs. 59.15%, +34 delays captured) due to linear boundary spillover into Standard Class.",
    ]

    return ModelPerformanceReport(
        model_name="CatBoost Champion",
        algorithm="Gradient Boosted Decision Trees (CatBoost v1.2.10)",
        status="Frozen Evaluation Benchmark",
        test_metrics=test_metrics,
        subgroup_metrics=subgroup_metrics,
        confusion_matrix=confusion_matrix,
        roc_curve_points=roc_points,
        pr_curve_points=pr_points,
        calibration_curve_points=calibration_points,
        key_audit_findings=key_findings,
    )

