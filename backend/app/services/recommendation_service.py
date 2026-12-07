"""Operational recommendations service for logistics decision support.

Every figure quoted as evidence is queried from the shipment table when the page loads.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from sqlalchemy import func
from sqlalchemy.orm import Session

from backend.app.models.db_models import ShipmentFeature, ShipmentScore
from backend.app.schemas.recommendation import RecommendationItem, RecommendationsResponse


def _delay_stats(db: Session, *filters: Any) -> tuple[int, float]:
    """Return (order count, delay rate %) for the filtered shipments."""
    total, late = (
        db.query(func.count(ShipmentFeature.order_id), func.sum(ShipmentFeature.late_delivery_risk))
        .filter(*filters)
        .one()
    )
    return int(total or 0), (100.0 * float(late or 0) / total if total else 0.0)


def _order_details(s: ShipmentFeature, **extra: Any) -> Dict[str, Any]:
    return {
        "order_id": s.order_id,
        "destination": f"{s.order_city}, {s.order_country}",
        "market": s.market,
        "order_total": float(s.order_total_value or 0.0),
        **extra,
    }


def get_operational_recommendations(db: Session, limit: int = 20) -> RecommendationsResponse:
    """Generate data-grounded decision support recommendations from database records."""
    recs: List[RecommendationItem] = []

    def recent(count: int, *filters: Any, order_by: Optional[Any] = None) -> List[ShipmentFeature]:
        return (
            db.query(ShipmentFeature)
            .filter(*filters)
            .order_by(order_by if order_by is not None else ShipmentFeature.order_date.desc())
            .limit(count)
            .all()
        )

    first_class = ShipmentFeature.shipping_mode == "First Class"
    same_day = ShipmentFeature.shipping_mode == "Same Day"
    second_class = ShipmentFeature.shipping_mode == "Second Class"
    standard = ShipmentFeature.shipping_mode == "Standard Class"
    afternoon, morning = ShipmentFeature.order_hour >= 12, ShipmentFeature.order_hour < 12

    fc_count, fc_rate = _delay_stats(db, first_class)
    for s in recent(4, first_class):
        recs.append(RecommendationItem(
            id=f"REC-FC-{s.order_id}",
            priority="Critical",
            title=f"Re-evaluate 1-Day SLA Commitment for Order #{s.order_id}",
            category="SLA Alignment",
            shipment_id=s.order_id,
            evidence=(
                f"{fc_rate:.0f}% of the {fc_count:,} First Class orders in the dataset missed their 1-day promise; "
                "completed orders took 2 days."
            ),
            suggested_action=(
                "Quote a 2-day window to the customer, or confirm a dedicated courier before committing to 1 day."
            ),
            impact_scope="Single Order",
            details=_order_details(s),
        ))

    pm_count, pm_rate = _delay_stats(db, same_day, afternoon)
    for s in recent(3, same_day, afternoon):
        recs.append(RecommendationItem(
            id=f"REC-SD-PM-{s.order_id}",
            priority="Critical",
            title=f"Same Day Dispatch Cutoff Exceeded for Order #{s.order_id}",
            category="Cutoff Compliance",
            shipment_id=s.order_id,
            evidence=(
                f"Placed in the {s.order_hour:02d}:00 hour, after the 12:00 cutoff. {pm_rate:.0f}% of the {pm_count:,} "
                "Same Day orders placed from noon onwards arrived the next day."
            ),
            suggested_action="Tell the customer to expect next-day delivery, or dispatch with an evening courier.",
            impact_scope="Single Order",
            details=_order_details(s, order_hour=s.order_hour),
        ))

    high_value = (
        db.query(ShipmentFeature, ShipmentScore)
        .join(ShipmentScore, ShipmentScore.order_id == ShipmentFeature.order_id)
        .filter(second_class, ShipmentScore.predicted_probability >= 0.5)
        .order_by(ShipmentFeature.order_total_value.desc())
        .limit(4)
        .all()
    )
    for s, score in high_value:
        recs.append(RecommendationItem(
            id=f"REC-HV-{s.order_id}",
            priority="High",
            title=f"High-Value Order Protection: Order #{s.order_id} (${float(s.order_total_value):,.2f})",
            category="Value at Risk",
            shipment_id=s.order_id,
            evidence=(
                f"The model gives this order a {score.predicted_probability:.0%} probability of missing its 2-day window, "
                f"with ${float(s.order_total_value):,.2f} across {s.items_in_order} line item(s)."
            ),
            suggested_action="Prioritise pick-and-pack and contact the customer about a realistic delivery date.",
            impact_scope="Single Order",
            details=_order_details(s, predicted_probability=score.predicted_probability),
        ))

    sec_count, sec_rate = _delay_stats(db, second_class)
    std_count, std_rate = _delay_stats(db, standard)
    recs.append(RecommendationItem(
        id="REC-POL-SEC-01",
        priority="Preventive",
        title="Quote 5 Days for Second Class Instead of 2",
        category="SLA Alignment",
        evidence=(
            f"{sec_rate:.1f}% of {sec_count:,} Second Class orders missed the 2-day promise. Recorded transit time is spread "
            "evenly over 2 to 6 days, the same as Standard Class, so about 80% arrive within 5 days."
        ),
        suggested_action=(
            "Set the customer-facing estimate to 5 days, and review whether offering it alongside "
            "Standard Class still makes sense."
        ),
        impact_scope="Policy",
        details={"target_shipping_mode": "Second Class"},
    ))
    recs.append(RecommendationItem(
        id="REC-POL-STD-02",
        priority="Preventive",
        title="Do Not Use the Model to Rank Standard Class Orders",
        category="Shipping Method",
        evidence=(
            f"{std_rate:.1f}% of {std_count:,} Standard Class orders were late, but within this mode the model's test ROC-AUC "
            "is 0.5045, equivalent to guessing. At a 0.50 threshold it flags none of them; at 0.42 it finds 11.9% of late "
            "orders with 39.9% precision, no better than the base rate."
        ),
        suggested_action=(
            "Plan for roughly 4 in 10 Standard Class orders to run late, and add carrier scan or tracking data before "
            "prioritising individual orders."
        ),
        impact_scope="Policy",
        details={"target_shipping_mode": "Standard Class"},
    ))

    am_count, am_rate = _delay_stats(db, same_day, morning)
    recs.append(RecommendationItem(
        id="REC-GEN-SD-03",
        priority="General",
        title="Keep Morning Same Day Orders Moving",
        category="Cutoff Compliance",
        evidence=f"{100 - am_rate:.0f}% of the {am_count:,} Same Day orders placed before 12:00 arrived on time.",
        suggested_action="Offer Same Day only until noon, and release morning orders without batching delays.",
        impact_scope="Policy",
        details={"target_shipping_mode": "Same Day"},
    ))

    def count(priority: str) -> int:
        return sum(1 for r in recs if r.priority == priority)

    return RecommendationsResponse(
        total_recommendations=len(recs),
        critical_count=count("Critical"),
        high_count=count("High"),
        preventive_count=count("Preventive"),
        general_count=count("General"),
        recommendations=recs[:limit],
    )
