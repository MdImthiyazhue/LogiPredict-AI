"""Shipments listing, search, and deep inspection routes for LogiPredict AI."""

from __future__ import annotations

from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from backend.app.core.database import get_db
from backend.app.schemas.shipment import ShipmentDetail, ShipmentListResponse
from backend.app.services.shipment_service import get_shipment_by_id, get_shipments

router = APIRouter(prefix="/shipments", tags=["Shipments"])


@router.get("", response_model=ShipmentListResponse)
def list_shipments(
    page: int = Query(1, ge=1, description="Page index (1-based)"),
    page_size: int = Query(25, ge=1, le=100, description="Items per page"),
    search: Optional[str] = Query(None, description="Search term for order ID, city, or market"),
    shipping_mode: Optional[str] = Query(None, description="Filter by shipping mode"),
    risk_filter: Optional[int] = Query(None, description="Filter by late_delivery_risk (0 or 1)"),
    market: Optional[str] = Query(None, description="Filter by geographic market"),
    customer_segment: Optional[str] = Query(None, description="Filter by customer tier"),
    min_probability: Optional[float] = Query(None, ge=0, le=1, description="Minimum predicted delay probability"),
    min_value: Optional[float] = Query(None, ge=0, description="Minimum order value in USD"),
    sort_by: str = Query("order_date", description="Field to sort by"),
    sort_dir: str = Query("desc", description="'asc' or 'desc'"),
    db: Session = Depends(get_db),
) -> ShipmentListResponse:
    """Retrieve filtered, sorted, paginated shipments from shipments_features table."""
    return get_shipments(
        db=db,
        page=page,
        page_size=page_size,
        search=search,
        shipping_mode=shipping_mode,
        risk_filter=risk_filter,
        market=market,
        customer_segment=customer_segment,
        min_probability=min_probability,
        min_value=min_value,
        sort_by=sort_by,
        sort_dir=sort_dir,
    )


@router.get("/{order_id}", response_model=ShipmentDetail)
def read_shipment(order_id: int, db: Session = Depends(get_db)) -> ShipmentDetail:
    """Retrieve complete feature details and on-the-fly model prediction for a specific order."""
    detail = get_shipment_by_id(db, order_id)
    if not detail:
        raise HTTPException(status_code=404, detail=f"Shipment order #{order_id} not found in database.")
    return detail
