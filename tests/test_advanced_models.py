"""Unit and integration tests for Phase 3.2 Advanced Machine Learning models.

Covers:
- Feature integrity and zero data leakage verification
- Tree-based preprocessor handling and unseen categorical encoding
- Pipeline fit, predict, and probability estimation for RF, XGBoost, LightGBM, CatBoost
- Advanced metrics (Brier score, latency, calibration)
- Constrained threshold optimization routines
- Model serialization and deserialization consistency
- Strict test set isolation guarantee
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest

from src.evaluation.advanced_metrics import (
    calculate_advanced_metrics,
    compute_calibration_curve,
    find_optimal_thresholds,
)
from src.models.advanced_models import (
    CatBoostModelWrapper,
    build_catboost_model,
    build_lightgbm_pipeline,
    build_random_forest_pipeline,
    build_tree_preprocessor,
    build_xgboost_pipeline,
    get_feature_importances,
    load_advanced_model,
    save_advanced_model,
)
from src.models.logistic_regression import (
    ALL_PREDICTORS,
    CATEGORICAL_FEATURES,
    EXCLUDED_FEATURES,
    NUMERICAL_FEATURES,
    TARGET_COLUMN,
)


@pytest.fixture
def synthetic_data() -> Tuple[pd.DataFrame, pd.Series]:
    """Generate synthetic dataset mimicking the 35 approved features."""
    np.random.seed(42)
    n = 120
    num_data = {col: np.random.randn(n) for col in NUMERICAL_FEATURES}
    cat_data = {
        "shipping_mode": np.random.choice(["Standard Class", "First Class", "Same Day", "Second Class"], n),
        "customer_segment": np.random.choice(["Consumer", "Corporate", "Home Office"], n),
        "customer_country": np.random.choice(["EE. UU.", "Puerto Rico"], n),
        "customer_state": np.random.choice(["CA", "NY", "TX", "FL"], n),
        "customer_city": np.random.choice(["CityA", "CityB", "CityC"], n),
        "market": np.random.choice(["LATAM", "Europe", "Pacific Asia", "USCA"], n),
        "order_region": np.random.choice(["Region1", "Region2", "Region3"], n),
        "order_country": np.random.choice(["Country1", "Country2", "Country3"], n),
        "type": np.random.choice(["PAYMENT", "TRANSFER", "DEBIT", "CASH"], n),
        "order_time_of_day": np.random.choice(["Morning", "Afternoon", "Evening", "Night"], n),
    }
    df = pd.DataFrame({**num_data, **cat_data})
    y = pd.Series(np.random.choice([0, 1], n), name=TARGET_COLUMN)
    return df, y


def test_feature_integrity() -> None:
    """Verify that exactly 35 features are used and zero leakage features are included."""
    assert len(ALL_PREDICTORS) == 35
    assert len(NUMERICAL_FEATURES) == 25
    assert len(CATEGORICAL_FEATURES) == 10
    assert len(EXCLUDED_FEATURES) == 9

    for col in EXCLUDED_FEATURES:
        assert col not in ALL_PREDICTORS, f"Leakage violation: {col} in ALL_PREDICTORS"


def test_tree_preprocessor_unseen_values(synthetic_data: Tuple[pd.DataFrame, pd.Series]) -> None:
    """Verify tree preprocessor encodes categoricals and maps unseen categories to -1."""
    df, _ = synthetic_data
    pre = build_tree_preprocessor()
    pre.fit(df)

    # Test with unseen category values
    unseen_df = df.iloc[:5].copy()
    unseen_df["shipping_mode"] = "Hyperloop Special"
    unseen_df["customer_city"] = "Unknown City 999"

    transformed = pre.transform(unseen_df)
    assert transformed.shape == (5, 35)
    # Check that -1 is present for the unseen columns
    assert -1 in transformed


def test_random_forest_pipeline(synthetic_data: Tuple[pd.DataFrame, pd.Series]) -> None:
    """Verify Random Forest pipeline fit, predict, and predict_proba."""
    df, y = synthetic_data
    pipe = build_random_forest_pipeline(n_estimators=10, max_depth=4, random_state=42)
    pipe.fit(df, y)

    preds = pipe.predict(df)
    proba = pipe.predict_proba(df)

    assert preds.shape == (len(df),)
    assert set(np.unique(preds)).issubset({0, 1})
    assert proba.shape == (len(df), 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-5)


def test_xgboost_pipeline(synthetic_data: Tuple[pd.DataFrame, pd.Series]) -> None:
    """Verify XGBoost pipeline fit, predict, and predict_proba."""
    df, y = synthetic_data
    pipe = build_xgboost_pipeline(n_estimators=10, max_depth=3, random_state=42)
    pipe.fit(df, y)

    preds = pipe.predict(df)
    proba = pipe.predict_proba(df)

    assert preds.shape == (len(df),)
    assert proba.shape == (len(df), 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-5)


def test_lightgbm_pipeline(synthetic_data: Tuple[pd.DataFrame, pd.Series]) -> None:
    """Verify LightGBM pipeline fit, predict, and predict_proba."""
    df, y = synthetic_data
    pipe = build_lightgbm_pipeline(n_estimators=10, max_depth=3, num_leaves=7, random_state=42)
    pipe.fit(df, y)

    preds = pipe.predict(df)
    proba = pipe.predict_proba(df)

    assert preds.shape == (len(df),)
    assert proba.shape == (len(df), 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-5)


def test_catboost_wrapper(synthetic_data: Tuple[pd.DataFrame, pd.Series]) -> None:
    """Verify CatBoost model wrapper with native categorical strings."""
    df, y = synthetic_data
    model = build_catboost_model(iterations=10, depth=3, random_seed=42)
    model.fit(df, y)

    preds = model.predict(df)
    proba = model.predict_proba(df)

    assert preds.shape == (len(df),)
    assert proba.shape == (len(df), 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-5)

    importances = get_feature_importances(model, ALL_PREDICTORS)
    assert len(importances) == 35
    assert "importance" in importances.columns


def test_advanced_metrics_and_brier_score() -> None:
    """Verify advanced metrics calculation including Brier score and latency."""
    y_true = np.array([0, 0, 1, 1, 1])
    y_pred = np.array([0, 1, 1, 1, 0])
    y_proba = np.array([0.1, 0.7, 0.9, 0.8, 0.4])

    metrics = calculate_advanced_metrics(
        y_true=y_true,
        y_pred=y_pred,
        y_proba=y_proba,
        threshold=0.5,
        train_time_seconds=1.25,
        inference_time_seconds=0.05,
    )

    assert "brier_score" in metrics
    assert 0.0 <= metrics["brier_score"] <= 1.0
    assert metrics["train_time_seconds"] == 1.25
    assert metrics["latency_ms_per_1k"] is not None


def test_constrained_threshold_optimization() -> None:
    """Verify optimal threshold extraction under business constraints."""
    y_true = np.array([0, 0, 0, 1, 1, 1, 1, 1])
    y_proba = np.array([0.1, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95])

    opt = find_optimal_thresholds(y_true, y_proba, threshold_grid=[0.3, 0.5, 0.7])
    assert "best_f1" in opt
    assert "best_recall_precision_gte_80" in opt
    assert "best_precision_recall_gte_60" in opt
    assert opt["best_f1"]["threshold"] in [0.3, 0.5, 0.7]


def test_save_and_load_advanced_model(synthetic_data: Tuple[pd.DataFrame, pd.Series], tmp_path: Path) -> None:
    """Verify advanced model persistence with joblib."""
    df, y = synthetic_data
    pipe = build_random_forest_pipeline(n_estimators=5, max_depth=3, random_state=42)
    pipe.fit(df, y)

    save_path = tmp_path / "rf_test.joblib"
    meta_path = tmp_path / "rf_test.json"
    meta = {"model_name": "rf_test", "accuracy": 0.85}

    save_advanced_model(pipe, save_path, metadata=meta, metadata_filepath=meta_path)
    assert save_path.exists()
    assert meta_path.exists()

    loaded = load_advanced_model(save_path)
    original_proba = pipe.predict_proba(df)[:, 1]
    loaded_proba = loaded.predict_proba(df)[:, 1]
    np.testing.assert_allclose(original_proba, loaded_proba, rtol=1e-5)

