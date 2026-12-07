"""Inference and batch scoring routes for LogiPredict AI."""

from __future__ import annotations

import io
from typing import Any, Dict, List, Optional
import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from sqlalchemy import desc
from sqlalchemy.orm import Session

from backend.app.core.database import get_db
from backend.app.models.db_models import PredictionHistory
from backend.app.schemas.prediction import (
    BatchPredictionResponse,
    PredictionInput,
    PredictionResponse,
)
from backend.app.services.prediction_service import (
    predict_batch_shipments,
    predict_single_shipment,
)

router = APIRouter(prefix="", tags=["Predictions"])


@router.post("/predict", response_model=PredictionResponse)
def run_single_prediction(
    data: PredictionInput,
    db: Session = Depends(get_db),
) -> PredictionResponse:
    """Execute risk prediction for a single shipment with genuine SHAP feature attributions."""
    try:
        return predict_single_shipment(data, db=db)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference execution failed: {str(e)}")


@router.post("/predict/batch", response_model=BatchPredictionResponse)
async def run_batch_prediction(
    file: UploadFile = File(..., description="CSV file containing shipment records"),
    db: Session = Depends(get_db),
) -> BatchPredictionResponse:
    """Execute batch delay risk scoring on uploaded CSV dataset."""
    if not file.filename or not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Invalid file format. Please upload a .csv file.")

    content = await file.read()
    if len(content) > 10 * 1024 * 1024:  # 10 MB limit
        raise HTTPException(status_code=400, detail="File size exceeds maximum 10 MB threshold.")

    try:
        df_uploaded = pd.read_csv(io.BytesIO(content))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV file: {str(e)}")

    if len(df_uploaded) == 0:
        raise HTTPException(status_code=400, detail="Uploaded CSV file contains zero data rows.")

    try:
        return predict_batch_shipments(df_uploaded, db=db)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch scoring failed: {str(e)}")


@router.get("/predictions/history", response_model=Dict[str, Any])
def list_prediction_history(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=5, le=100),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Retrieve logged prediction history with risk tiers and explanations."""
    offset = (page - 1) * page_size
    query = db.query(PredictionHistory).order_by(desc(PredictionHistory.created_at))
    total = query.count()
    records = query.offset(offset).limit(page_size).all()

    items = [
        {
            "id": r.id,
            "prediction_id": r.prediction_id,
            "order_id": r.order_id,
            "shipping_mode": r.shipping_mode,
            "days_for_shipment_scheduled": r.days_for_shipment_scheduled,
            "order_hour": r.order_hour,
            "order_total_value": float(r.order_total_value or 0.0),
            "customer_segment": r.customer_segment,
            "market": r.market,
            "predicted_probability": float(r.predicted_probability),
            "predicted_class": r.predicted_class,
            "risk_category": r.risk_category,
            "explanation_summary": r.explanation_summary,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in records
    ]

    total_pages = (total + page_size - 1) // page_size if total > 0 else 1
    return {
        "items": items,
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
    }

