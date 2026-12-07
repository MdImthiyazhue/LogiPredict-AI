"""Pydantic schemas for shipment risk prediction and explanations."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class FeatureContribution(BaseModel):
    """Local feature attribution from SHAP/tree-explainer."""
    feature: str
    feature_label: str
    feature_value: Any
    contribution: float = Field(..., description="SHAP attribution value in log-odds space")
    direction: str = Field(..., description="'increases_risk' or 'decreases_risk'")
    percentage_influence: float = Field(..., description="Relative magnitude share")
    description: str


class PredictionInput(BaseModel):
    """Prediction input payload containing strictly prediction-time attributes."""
    order_id: Optional[int] = Field(None, description="Optional Order identifier for tracking")
    shipping_mode: str = Field("Standard Class", description="Shipping mode: Standard Class, Second Class, First Class, Same Day")
    days_for_shipment_scheduled: Optional[int] = Field(None, description="Scheduled SLA days (auto-filled from mode if omitted)")
    order_total_value: float = Field(150.0, ge=0.0, description="Net order total value in USD")
    gross_order_value: float = Field(150.0, ge=0.0, description="Gross order value before discounts")
    total_discount: float = Field(0.0, ge=0.0, description="Total discount applied")
    total_quantity: int = Field(1, ge=1, description="Total items quantity")
    items_in_order: int = Field(1, ge=1, description="Number of distinct order item lines")
    average_item_price: float = Field(150.0, ge=0.0, description="Average unit price")
    average_discount_rate: float = Field(0.0, ge=0.0, le=1.0, description="Average discount rate percentage")
    total_order_profit: float = Field(25.0, description="Estimated order profit")
    order_profit_margin: float = Field(0.1667, description="Order profit margin")
    effective_discount_ratio: float = Field(0.0, description="Effective discount ratio")
    average_quantity_per_item: float = Field(1.0, description="Average quantity per distinct item")
    unique_categories: int = Field(1, ge=1, description="Number of unique product categories")
    unique_departments: int = Field(1, ge=1, description="Number of unique departments")
    unique_products: int = Field(1, ge=1, description="Number of unique products")
    order_year: int = Field(2018, description="Order placement calendar year")
    order_month: int = Field(1, ge=1, le=12, description="Order placement month (1-12)")
    order_quarter: int = Field(1, ge=1, le=4, description="Order placement quarter (1-4)")
    order_day: int = Field(15, ge=1, le=31, description="Day of month (1-31)")
    order_dayofweek: int = Field(2, ge=0, le=6, description="Day of week (0=Monday, 6=Sunday)")
    order_hour: int = Field(14, ge=0, le=23, description="Hour of order placement (0-23)")
    order_time_of_day: Optional[str] = Field(None, description="Ignored; always derived from order_hour")
    is_weekend: int = Field(0, ge=0, le=1, description="1 if order placed on weekend else 0")
    is_expedited_shipping: Optional[int] = Field(None, description="1 if Same Day or First Class else 0")
    is_multi_item_order: Optional[int] = Field(None, description="1 if items_in_order > 1 else 0")
    is_domestic_destination: int = Field(0, ge=0, le=1, description="1 if destination country matches source country")
    is_same_state: int = Field(0, ge=0, le=1, description="1 if destination state matches customer state")
    customer_country: str = Field("EE. UU.", description="Customer country code/name")
    customer_state: str = Field("CA", description="Customer state")
    customer_city: str = Field("Los Angeles", description="Customer city")
    customer_zipcode: str = Field("90001", description="Customer postal code")
    customer_segment: str = Field("Consumer", description="Consumer, Corporate, Home Office")
    market: str = Field("Europe", description="Geographic destination market (Europe, Pacific Asia, LATAM, etc.)")
    order_region: str = Field("Western Europe", description="Destination geographical region")
    order_country: str = Field("Francia", description="Destination country, in the dataset's Spanish spelling")
    order_state: str = Field("Île-de-France", description="Destination state")
    order_city: str = Field("Paris", description="Destination city")
    type: str = Field("PAYMENT", description="Payment type (DEBIT, TRANSFER, PAYMENT, CASH)")
    latitude: float = Field(34.0522, description="Origin latitude coordinate")
    longitude: float = Field(-118.2437, description="Origin longitude coordinate")

    save_to_history: bool = Field(True, description="Whether to log this prediction in database history")


class PredictionResponse(BaseModel):
    """Output prediction payload with risk category and SHAP attributions."""
    prediction_id: str
    order_id: Optional[int] = None
    predicted_class: int = Field(..., description="1 for Delayed risk, 0 for On-Time")
    predicted_probability: float = Field(..., description="Calibrated delay probability in [0, 1]")
    risk_category: str = Field(..., description="Low, Moderate, High, or Critical Risk")
    decision_threshold: float = Field(0.50, description="Decision threshold applied")
    base_value_log_odds: float
    base_value_probability: float
    explanation_summary: str
    feature_contributions: List[FeatureContribution]
    model_name: str = "CatBoost Champion (Phase 3.2)"
    model_limitation_notice: str = (
        "Notice: Model evaluated on historical DataCo dataset. Phase 3.4 integrity audit identified "
        "that delay probability strongly reflects synthetic carrier SLAs and order placement hour rules, "
        "with Standard Class predictions clustering below threshold 0.50. Real-time telematics are recommended."
    )


class BatchPredictionRow(BaseModel):
    """Single row outcome within a batch prediction."""
    row_index: int
    order_id: Optional[int] = None
    shipping_mode: str
    predicted_probability: Optional[float] = None
    predicted_class: Optional[int] = None
    risk_category: Optional[str] = None
    status: str = "success"
    error_message: Optional[str] = None


class BatchPredictionResponse(BaseModel):
    """Batch prediction response containing summary and individual results."""
    batch_id: str
    total_rows: int
    valid_rows: int
    invalid_rows: int
    risk_distribution: Dict[str, int]
    mean_delay_probability: float
    results: List[BatchPredictionRow]
    model_name: str = "CatBoost Champion (Phase 3.2)"

