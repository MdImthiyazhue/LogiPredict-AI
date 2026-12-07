"""Inference, SHAP attributions, and batch scoring service for LogiPredict AI."""

from __future__ import annotations

import io
import json
import logging
import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from catboost import Pool
from sqlalchemy.orm import Session

from backend.app.core import config
from backend.app.core.database import get_engine
from backend.app.models.db_models import PredictionHistory
from backend.app.schemas.prediction import (
    BatchPredictionResponse,
    BatchPredictionRow,
    FeatureContribution,
    PredictionInput,
    PredictionResponse,
)
from src.models.advanced_models import CatBoostModelWrapper, load_advanced_model
from src.models.logistic_regression import ALL_PREDICTORS, CATEGORICAL_FEATURES, NUMERICAL_FEATURES

logger = logging.getLogger("logipredict.backend.prediction_service")

# Global singleton model cache
_champion_model: Optional[CatBoostModelWrapper] = None

# Human-readable feature descriptions
FEATURE_DESCRIPTIONS: Dict[str, str] = {
    "shipping_mode": "Carrier fulfillment class (Same Day, First Class, Second Class, Standard Class)",
    "days_for_shipment_scheduled": "Scheduled delivery SLA target in calendar days",
    "order_hour": "Time of day order was placed (0-23 hours)",
    "order_time_of_day": "Broad time window (morning, afternoon, evening, night)",
    "is_expedited_shipping": "Indicator for high-urgency fulfillment tiers (First Class or Same Day)",
    "order_total_value": "Net total dollar amount of order after discounts",
    "gross_order_value": "Gross total dollar value before discounts",
    "total_discount": "Total monetary discount deducted from order",
    "total_quantity": "Total physical items ordered across all line items",
    "items_in_order": "Number of distinct product lines within order",
    "average_item_price": "Mean unit price per item in the shipment",
    "average_discount_rate": "Mean discount percentage across line items",
    "total_order_profit": "Net profit margin contribution from order",
    "order_profit_margin": "Profit margin as ratio of net order value",
    "effective_discount_ratio": "Monetary discount divided by gross order value",
    "customer_segment": "Customer classification tier (Consumer, Corporate, Home Office)",
    "market": "Global destination theatre (Europe, Pacific Asia, LATAM, etc.)",
    "order_region": "Geographic destination delivery territory",
    "order_country": "Destination country",
    "order_city": "Destination delivery municipality",
    "customer_country": "Customer billing/residence country",
    "customer_state": "Customer billing state or administrative district",
    "type": "Transaction payment protocol (DEBIT, TRANSFER, PAYMENT, CASH)",
    "is_weekend": "Indicator if order occurred on Saturday or Sunday",
    "is_domestic_destination": "Whether origin country equals destination country",
    "is_same_state": "Whether origin state equals destination state",
    "order_month": "Calendar month of order submission",
    "order_dayofweek": "Day of week order was placed (0=Monday, 6=Sunday)",
}


def get_model() -> CatBoostModelWrapper:
    """Load and cache frozen CatBoost champion model."""
    global _champion_model
    if _champion_model is not None:
        return _champion_model

    if not config.MODEL_PATH.exists():
        raise FileNotFoundError(f"Champion model not found at {config.MODEL_PATH}")

    logger.info("Loading frozen CatBoost champion model from %s", config.MODEL_PATH)
    _champion_model = load_advanced_model(str(config.MODEL_PATH))
    return _champion_model


def classify_risk(probability: float) -> str:
    """Categorize probability into defensible operational risk tiers."""
    if probability < 0.35:
        return "Low Risk"
    if probability < 0.50:
        return "Moderate Risk"
    if probability < 0.75:
        return "High Risk"
    return "Critical Risk"


def time_of_day(hour: int) -> str:
    """Map an hour to the window used in training (src.feature_engineering)."""
    return ("night", "morning", "afternoon", "evening")[hour // 6]


def prepare_input_dataframe(data: PredictionInput) -> pd.DataFrame:
    """Convert PredictionInput payload into strict ALL_PREDICTORS feature DataFrame."""
    raw_dict = data.model_dump()

    # Automatic deterministic SLA derivation if omitted
    mode = raw_dict.get("shipping_mode", "Standard Class")
    if raw_dict.get("days_for_shipment_scheduled") is None:
        sla_map = {"Same Day": 0, "First Class": 1, "Second Class": 2, "Standard Class": 4}
        raw_dict["days_for_shipment_scheduled"] = sla_map.get(mode, 4)

    # Automatic expedited shipping indicator
    if raw_dict.get("is_expedited_shipping") is None:
        raw_dict["is_expedited_shipping"] = 1 if mode in ["Same Day", "First Class"] else 0

    # Always derived from the hour so the two can never disagree. Same windows as training.
    raw_dict["order_time_of_day"] = time_of_day(raw_dict["order_hour"])

    if raw_dict.get("is_multi_item_order") is None:
        raw_dict["is_multi_item_order"] = 1 if raw_dict.get("items_in_order", 1) > 1 else 0

    # Ensure all approved predictors exist
    row: Dict[str, Any] = {}
    for col in ALL_PREDICTORS:
        val = raw_dict.get(col)
        if val is None:
            # Default fallbacks
            if col in NUMERICAL_FEATURES:
                val = 0.0
            else:
                val = "Unknown"
        row[col] = val

    df = pd.DataFrame([row])
    # Enforce categorical strings
    for col in CATEGORICAL_FEATURES:
        if col in df.columns:
            df[col] = df[col].astype(str)

    # Enforce numerical floats/ints
    for col in NUMERICAL_FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    return df[ALL_PREDICTORS]


def compute_shap_explanations(
    model: CatBoostModelWrapper,
    df_features: pd.DataFrame,
) -> Tuple[float, List[FeatureContribution]]:
    """Compute exact SHAP tree attributions using CatBoost's native feature importance engine."""
    prep_df = model._prepare_data(df_features)
    pool = Pool(prep_df, cat_features=model.cat_features)
    raw_shap = model.model_.get_feature_importance(pool, type="ShapValues")

    base_val = float(raw_shap[0, -1])
    feature_values = raw_shap[0, :-1]

    total_abs = float(np.sum(np.abs(feature_values))) or 1.0

    contributions: List[FeatureContribution] = []
    for col, val, shap_val in zip(ALL_PREDICTORS, df_features.iloc[0], feature_values):
        shap_f = float(shap_val)
        direction = "increases_risk" if shap_f > 0 else "decreases_risk"
        pct = round((abs(shap_f) / total_abs) * 100, 1)

        clean_label = col.replace("_", " ").title()
        desc = FEATURE_DESCRIPTIONS.get(col, f"Attribute: {col}")
        clean_val = val.item() if hasattr(val, "item") else val

        contributions.append(
            FeatureContribution(
                feature=col,
                feature_label=clean_label,
                feature_value=clean_val,
                contribution=round(shap_f, 4),
                direction=direction,
                percentage_influence=pct,
                description=desc,
            )
        )

    # Sort by absolute impact
    contributions.sort(key=lambda x: abs(x.contribution), reverse=True)
    return base_val, contributions


def predict_single_shipment(
    data: PredictionInput,
    db: Optional[Session] = None,
) -> PredictionResponse:
    """Execute single shipment prediction, generate SHAP attributions, and optionally log."""
    model = get_model()
    df_features = prepare_input_dataframe(data)

    proba = float(model.predict_proba(df_features)[0, 1])
    pred_class = 1 if proba >= 0.50 else 0
    risk_cat = classify_risk(proba)

    base_val_log_odds, contributions = compute_shap_explanations(model, df_features)
    base_val_prob = float(1 / (1 + np.exp(-base_val_log_odds)))

    # Format human explanation
    top_pos = [c for c in contributions if c.direction == "increases_risk"][:2]
    top_neg = [c for c in contributions if c.direction == "decreases_risk"][:2]

    pos_text = ", ".join([f"{c.feature_label} ({c.feature_value})" for c in top_pos]) or "none"
    neg_text = ", ".join([f"{c.feature_label} ({c.feature_value})" for c in top_neg]) or "none"

    summary = (
        f"Predicted delay probability is {proba:.1%} ({risk_cat}). "
        f"Primary factors escalating delivery risk: {pos_text}. "
        f"Factors mitigating delivery risk: {neg_text}."
    )

    pred_id = f"pred_{uuid.uuid4().hex[:12]}"

    # Save to database history if enabled and DB session available
    if data.save_to_history and db is not None:
        try:
            top_feats_json = json.dumps([c.model_dump() for c in contributions[:8]], default=str)
            history_record = PredictionHistory(
                prediction_id=pred_id,
                order_id=data.order_id,
                shipping_mode=data.shipping_mode,
                days_for_shipment_scheduled=int(df_features["days_for_shipment_scheduled"].iloc[0]),
                order_hour=data.order_hour,
                order_time_of_day=time_of_day(data.order_hour),
                order_total_value=data.order_total_value,
                total_quantity=data.total_quantity,
                customer_segment=data.customer_segment,
                market=data.market,
                order_region=data.order_region,
                predicted_probability=round(proba, 4),
                predicted_class=pred_class,
                risk_category=risk_cat,
                explanation_summary=summary,
                top_features_json=top_feats_json,
            )
            db.add(history_record)
            db.commit()
        except Exception as e:
            logger.error("Failed to log prediction to history: %s", e)
            db.rollback()

    return PredictionResponse(
        prediction_id=pred_id,
        order_id=data.order_id,
        predicted_class=pred_class,
        predicted_probability=round(proba, 4),
        risk_category=risk_cat,
        decision_threshold=0.50,
        base_value_log_odds=round(base_val_log_odds, 4),
        base_value_probability=round(base_val_prob, 4),
        explanation_summary=summary,
        feature_contributions=contributions[:8],  # Top 8 most impactful features
    )


def predict_batch_shipments(
    df_raw: pd.DataFrame,
    db: Optional[Session] = None,
) -> BatchPredictionResponse:
    """Score a batch of shipments uploaded via CSV."""
    model = get_model()
    batch_id = f"batch_{uuid.uuid4().hex[:10]}"

    results: List[BatchPredictionRow] = []
    risk_counts: Dict[str, int] = {"Low Risk": 0, "Moderate Risk": 0, "High Risk": 0, "Critical Risk": 0}
    probabilities: List[float] = []

    valid_count = 0
    invalid_count = 0

    for idx, row in df_raw.iterrows():
        try:
            # Map columns to PredictionInput defaults where missing
            row_dict = row.to_dict()
            pred_input = PredictionInput(**row_dict, save_to_history=False)
            df_feat = prepare_input_dataframe(pred_input)

            p = float(model.predict_proba(df_feat)[0, 1])
            cls_ = 1 if p >= 0.50 else 0
            rc = classify_risk(p)

            risk_counts[rc] = risk_counts.get(rc, 0) + 1
            probabilities.append(p)
            valid_count += 1

            results.append(
                BatchPredictionRow(
                    row_index=idx,
                    order_id=row_dict.get("order_id"),
                    shipping_mode=str(row_dict.get("shipping_mode", "Standard Class")),
                    predicted_probability=round(p, 4),
                    predicted_class=cls_,
                    risk_category=rc,
                    status="success",
                )
            )
        except Exception as err:
            invalid_count += 1
            results.append(
                BatchPredictionRow(
                    row_index=idx,
                    order_id=row.get("order_id") if isinstance(row, dict) else None,
                    shipping_mode=str(row.get("shipping_mode", "Unknown")),
                    status="error",
                    error_message=str(err),
                )
            )

    mean_prob = float(np.mean(probabilities)) if probabilities else 0.0

    return BatchPredictionResponse(
        batch_id=batch_id,
        total_rows=len(df_raw),
        valid_rows=valid_count,
        invalid_rows=invalid_count,
        risk_distribution=risk_counts,
        mean_delay_probability=round(mean_prob, 4),
        results=results,
    )
