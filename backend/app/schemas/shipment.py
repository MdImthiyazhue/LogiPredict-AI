"""Pydantic schemas for shipment exploration and detailed inspection."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel


class ShipmentListItem(BaseModel):
    """Compact shipment summary item for list views."""
    order_id: int
    order_date: datetime
    shipping_mode: str
    days_for_shipment_scheduled: int
    items_in_order: int
    total_quantity: int
    order_total_value: float
    customer_segment: Optional[str]
    market: Optional[str]
    order_region: Optional[str]
    order_country: Optional[str]
    order_city: Optional[str]
    late_delivery_risk: int
    predicted_probability: Optional[float] = None
    risk_category: Optional[str] = None


class ShipmentListResponse(BaseModel):
    """Paginated list of shipments."""
    items: List[ShipmentListItem]
    total: int
    page: int
    page_size: int
    total_pages: int


class ShipmentDetail(BaseModel):
    """Complete shipment feature payload for deep inspection."""
    order_id: int
    order_date: datetime
    late_delivery_risk: int
    shipping_mode: str
    days_for_shipment_scheduled: int
    items_in_order: int
    total_quantity: int
    order_total_value: float
    gross_order_value: float
    total_discount: Optional[float]
    average_item_price: Optional[float]
    average_discount_rate: Optional[float]
    total_order_profit: Optional[float]
    unique_categories: Optional[int]
    unique_departments: Optional[int]
    unique_products: Optional[int]
    order_year: Optional[int]
    order_month: Optional[int]
    order_quarter: Optional[int]
    order_day: Optional[int]
    order_dayofweek: Optional[int]
    order_hour: Optional[int]
    is_weekend: Optional[int]
    order_time_of_day: Optional[str]
    is_expedited_shipping: Optional[int]
    is_multi_item_order: Optional[int]
    average_quantity_per_item: Optional[float]
    effective_discount_ratio: Optional[float]
    order_profit_margin: Optional[float]
    is_domestic_destination: Optional[int]
    is_same_state: Optional[int]
    customer_country: Optional[str]
    customer_state: Optional[str]
    customer_city: Optional[str]
    customer_zipcode: Optional[str]
    customer_segment: Optional[str]
    market: Optional[str]
    order_region: Optional[str]
    order_country: Optional[str]
    order_state: Optional[str]
    order_city: Optional[str]
    type: Optional[str]
    latitude: Optional[float]
    longitude: Optional[float]
    
    # Model evaluation on-the-fly
    model_prediction: Optional[Dict[str, Any]] = None

