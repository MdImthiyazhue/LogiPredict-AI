"""Shipment querying and detailed retrieval service for LogiPredict AI."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from sqlalchemy import asc, desc
from sqlalchemy.orm import Session

from backend.app.models.db_models import ShipmentFeature, ShipmentScore
from backend.app.schemas.shipment import (
    ShipmentDetail,
    ShipmentListItem,
    ShipmentListResponse,
)
from backend.app.services.prediction_service import PredictionInput, predict_single_shipment

SORTABLE_COLUMNS = {
    "order_id": ShipmentFeature.order_id,
    "order_date": ShipmentFeature.order_date,
    "shipping_mode": ShipmentFeature.shipping_mode,
    "order_total_value": ShipmentFeature.order_total_value,
    "total_quantity": ShipmentFeature.total_quantity,
    "items_in_order": ShipmentFeature.items_in_order,
    "late_delivery_risk": ShipmentFeature.late_delivery_risk,
    "market": ShipmentFeature.market,
    "predicted_probability": ShipmentScore.predicted_probability,
}

logger = logging.getLogger("logipredict.backend.shipment_service")


def get_shipments(
    db: Session,
    page: int = 1,
    page_size: int = 25,
    search: Optional[str] = None,
    shipping_mode: Optional[str] = None,
    risk_filter: Optional[int] = None,
    market: Optional[str] = None,
    customer_segment: Optional[str] = None,
    min_probability: Optional[float] = None,
    min_value: Optional[float] = None,
    sort_by: str = "order_date",
    sort_dir: str = "desc",
) -> ShipmentListResponse:
    """Retrieve filtered, sorted, paginated shipments from shipments_features table."""
    page = max(1, page)
    page_size = max(5, min(100, page_size))
    offset = (page - 1) * page_size

    query = db.query(ShipmentFeature, ShipmentScore).outerjoin(
        ShipmentScore, ShipmentScore.order_id == ShipmentFeature.order_id
    )

    # Filters
    if shipping_mode and shipping_mode != "all":
        query = query.filter(ShipmentFeature.shipping_mode == shipping_mode)
    if risk_filter is not None and risk_filter in (0, 1):
        query = query.filter(ShipmentFeature.late_delivery_risk == risk_filter)
    if market and market != "all":
        query = query.filter(ShipmentFeature.market == market)
    if customer_segment and customer_segment != "all":
        query = query.filter(ShipmentFeature.customer_segment == customer_segment)

    if min_probability is not None:
        query = query.filter(ShipmentScore.predicted_probability >= min_probability)
    if min_value is not None:
        query = query.filter(ShipmentFeature.order_total_value >= min_value)

    # Search
    if search and search.strip():
        term = f"%{search.strip()}%"
        if search.strip().isdigit():
            query = query.filter(
                (ShipmentFeature.order_id == int(search.strip()))
                | (ShipmentFeature.order_city.ilike(term))
                | (ShipmentFeature.customer_city.ilike(term))
            )
        else:
            query = query.filter(
                (ShipmentFeature.order_city.ilike(term))
                | (ShipmentFeature.customer_city.ilike(term))
                | (ShipmentFeature.order_country.ilike(term))
                | (ShipmentFeature.market.ilike(term))
            )

    total = query.count()

    # Sorting
    sort_column = SORTABLE_COLUMNS.get(sort_by, ShipmentFeature.order_date)
    if sort_dir.lower() == "asc":
        query = query.order_by(asc(sort_column), ShipmentFeature.order_id)
    else:
        query = query.order_by(desc(sort_column), desc(ShipmentFeature.order_id))

    items_db = query.offset(offset).limit(page_size).all()

    items = [
        ShipmentListItem(
            order_id=item.order_id,
            order_date=item.order_date,
            shipping_mode=item.shipping_mode,
            days_for_shipment_scheduled=item.days_for_shipment_scheduled,
            items_in_order=item.items_in_order,
            total_quantity=item.total_quantity,
            order_total_value=float(item.order_total_value or 0.0),
            customer_segment=item.customer_segment,
            market=item.market,
            order_region=item.order_region,
            order_country=item.order_country,
            order_city=item.order_city,
            late_delivery_risk=item.late_delivery_risk,
            predicted_probability=score.predicted_probability if score else None,
            risk_category=score.risk_category if score else None,
        )
        for item, score in items_db
    ]

    total_pages = (total + page_size - 1) // page_size if total > 0 else 1
    return ShipmentListResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )


NUMERIC_COLUMNS = (
    "order_total_value", "gross_order_value", "total_discount", "average_item_price",
    "average_discount_rate", "total_order_profit", "average_quantity_per_item",
    "effective_discount_ratio", "order_profit_margin", "latitude", "longitude",
)


def shipment_to_dict(record: ShipmentFeature) -> Dict[str, Any]:
    """Convert an ORM row to plain values, with database decimals as floats."""
    data = {c.name: getattr(record, c.name) for c in record.__table__.columns}
    for key in NUMERIC_COLUMNS:
        if data.get(key) is not None:
            data[key] = float(data[key])
    return data


def get_shipment_by_id(db: Session, order_id: int) -> Optional[ShipmentDetail]:
    """Retrieve full shipment feature details and evaluate model prediction."""
    record = db.query(ShipmentFeature).filter(ShipmentFeature.order_id == order_id).first()
    if not record:
        return None

    data = shipment_to_dict(record)
    try:
        prediction = predict_single_shipment(PredictionInput(**{**data, "save_to_history": False}))
        data["model_prediction"] = {
            "predicted_probability": prediction.predicted_probability,
            "predicted_class": prediction.predicted_class,
            "risk_category": prediction.risk_category,
            "decision_threshold": prediction.decision_threshold,
            "top_features": [c.model_dump() for c in prediction.feature_contributions[:5]],
            "historical_match": prediction.predicted_class == record.late_delivery_risk,
        }
    except Exception as err:
        logger.warning("Could not score order %s: %s", order_id, err)
        data["model_prediction"] = None

    return ShipmentDetail(**data)
