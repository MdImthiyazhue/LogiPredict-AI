"""Model metadata and governance performance routes for LogiPredict AI."""

from __future__ import annotations

import json
from typing import Any, Dict
from fastapi import APIRouter

from backend.app.core import config
from backend.app.schemas.analytics import ModelPerformanceReport
from backend.app.services.analytics_service import get_model_performance_report
from src.models.logistic_regression import ALL_PREDICTORS, CATEGORICAL_FEATURES, NUMERICAL_FEATURES

router = APIRouter(prefix="/model", tags=["Model Governance"])


@router.get("/info", response_model=Dict[str, Any])
def read_model_info() -> Dict[str, Any]:
    """Retrieve champion model metadata, training configuration, and feature taxonomy."""
    best_params = {"iterations": 150, "depth": 7, "learning_rate": 0.08, "l2_leaf_reg": 3.0}
    if config.BENCHMARK_META_PATH.exists():
        try:
            with open(config.BENCHMARK_META_PATH, "r", encoding="utf-8") as f:
                meta = json.load(f)
                best_params = meta.get("best_hyperparameters", {}).get("catboost", best_params)
        except Exception:
            pass

    return {
        "model_name": "CatBoost Champion",
        "version": "Phase 3.2 Benchmark Freeze",
        "algorithm": "Gradient Boosted Decision Trees",
        "framework": "CatBoost v1.2.10",
        "hyperparameters": best_params,
        "feature_count": len(ALL_PREDICTORS),
        "target_column": "late_delivery_risk",
        "decision_thresholds": {
            "default": 0.50,
            "constrained_recall": 0.42,
        },
        "taxonomy": {
            "numerical_features_count": len(NUMERICAL_FEATURES),
            "categorical_features_count": len(CATEGORICAL_FEATURES),
            "approved_predictors": ALL_PREDICTORS,
            "excluded_leakage_features": [
                "Days for shipping (real)",
                "shipping date (DateOrders)",
                "Delivery Status",
                "Order Status",
                "late_delivery_risk",
            ],
        },
        "training_data": {
            "train_orders": 39950,
            "validation_orders": 9876,
            "test_orders": 13068,
            "total_orders": 62894,
            "split_methodology": "Chronological Out-of-Time Partitioning",
        },
    }


@router.get("/performance", response_model=ModelPerformanceReport)
def read_model_performance() -> ModelPerformanceReport:
    """Retrieve full test evaluation metrics, confusion matrices, ROC/PR curves, and Phase 3.4 integrity audit disclosures."""
    return get_model_performance_report()

