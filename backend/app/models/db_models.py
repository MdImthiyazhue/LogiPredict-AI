"""SQLAlchemy database models for LogiPredict AI."""

from __future__ import annotations

from datetime import datetime
from sqlalchemy import (
    Column,
    BigInteger,
    Float,
    Integer,
    Numeric,
    String,
    DateTime,
    Text,
)

from backend.app.core.database import Base


class ShipmentFeature(Base):
    """Maps to shipments_features table containing 62,894 consolidated orders."""
    __tablename__ = "shipments_features"

    order_id = Column(BigInteger, primary_key=True, index=True)
    order_date = Column(DateTime, nullable=False)
    late_delivery_risk = Column(Integer, nullable=False)
    shipping_mode = Column(String(64), nullable=False)
    days_for_shipment_scheduled = Column(Integer, nullable=False)
    items_in_order = Column(Integer, nullable=False)
    total_quantity = Column(Integer, nullable=False)
    order_total_value = Column(Numeric(12, 2), nullable=False)
    gross_order_value = Column(Numeric(12, 2), nullable=False)
    total_discount = Column(Numeric(12, 2))
    average_item_price = Column(Numeric(12, 2))
    average_discount_rate = Column(Numeric(8, 4))
    total_order_profit = Column(Numeric(12, 2))
    unique_categories = Column(Integer)
    unique_departments = Column(Integer)
    unique_products = Column(Integer)
    order_year = Column(Integer)
    order_month = Column(Integer)
    order_quarter = Column(Integer)
    order_day = Column(Integer)
    order_dayofweek = Column(Integer)
    order_hour = Column(Integer)
    is_weekend = Column(Integer)
    order_time_of_day = Column(String(32))
    is_expedited_shipping = Column(Integer)
    is_multi_item_order = Column(Integer)
    average_quantity_per_item = Column(Numeric(8, 2))
    effective_discount_ratio = Column(Numeric(8, 4))
    order_profit_margin = Column(Numeric(8, 4))
    is_domestic_destination = Column(Integer)
    is_same_state = Column(Integer)
    customer_country = Column(String(64))
    customer_state = Column(String(64))
    customer_city = Column(String(128))
    customer_zipcode = Column(String(32))
    customer_segment = Column(String(64))
    market = Column(String(64))
    order_region = Column(String(64))
    order_country = Column(String(64))
    order_state = Column(String(128))
    order_city = Column(String(128))
    type = Column(String(64))
    latitude = Column(Numeric(10, 6))
    longitude = Column(Numeric(10, 6))
    created_at = Column(DateTime, default=datetime.utcnow)


class ShipmentScore(Base):
    """Champion-model delay probability for every order, computed when the data is loaded."""
    __tablename__ = "shipment_scores"

    order_id = Column(BigInteger, primary_key=True, autoincrement=False)
    predicted_probability = Column(Float, nullable=False, index=True)
    risk_category = Column(String(32), nullable=False, index=True)


class PredictionHistory(Base):
    """Maps to predictions_history table storing inference results."""
    __tablename__ = "predictions_history"

    id = Column(BigInteger, primary_key=True, autoincrement=True)
    prediction_id = Column(String(64), unique=True, nullable=False, index=True)
    order_id = Column(BigInteger, nullable=True, index=True)
    shipping_mode = Column(String(64), nullable=False)
    days_for_shipment_scheduled = Column(Integer, nullable=False)
    order_hour = Column(Integer, nullable=True)
    order_time_of_day = Column(String(32), nullable=True)
    order_total_value = Column(Numeric(12, 2), nullable=True)
    total_quantity = Column(Integer, nullable=True)
    customer_segment = Column(String(64), nullable=True)
    market = Column(String(64), nullable=True)
    order_region = Column(String(64), nullable=True)
    predicted_probability = Column(Numeric(6, 4), nullable=False)
    predicted_class = Column(Integer, nullable=False)
    risk_category = Column(String(32), nullable=False)
    explanation_summary = Column(Text, nullable=True)
    top_features_json = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)

