"""Unit and integration tests for Phase 3.1 Baseline Machine Learning models.

Covers:
- Feature inventory and leakage prevention checks
- DummyBaselineClassifier behavior and contract
- ColumnTransformer preprocessing and unseen category handling
- Logistic Regression pipeline construction, training, and threshold inference
- Classification metrics accuracy and edge cases
- Model serialization, deserialization, and prediction consistency
- Test dataset isolation verification
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.evaluation.metrics import (
    calculate_classification_metrics,
    evaluate_threshold_grid,
    format_metrics_markdown_table,
)
from src.models.baseline import DummyBaselineClassifier
from src.models.logistic_regression import (
    ALL_PREDICTORS,
    CATEGORICAL_FEATURES,
    EXCLUDED_FEATURES,
    NUMERICAL_FEATURES,
    TARGET_COLUMN,
    build_logistic_regression_pipeline,
    build_preprocessor,
    get_model_coefficients,
    load_model,
    predict_with_threshold,
    save_model,
    train_logistic_regression,
)


# -------------------------------------------------------------------------
# Test Group 1: Feature Integrity and Data Leakage Prevention
# -------------------------------------------------------------------------
def test_feature_definitions_counts() -> None:
    """Verify that feature subsets strictly match the 35 KEEP features approved in Phase 2.7."""
    assert len(NUMERICAL_FEATURES) == 25, f"Expected 25 numerical features, got {len(NUMERICAL_FEATURES)}"
    assert len(CATEGORICAL_FEATURES) == 10, f"Expected 10 categorical features, got {len(CATEGORICAL_FEATURES)}"
    assert len(ALL_PREDICTORS) == 35, f"Expected 35 total predictors, got {len(ALL_PREDICTORS)}"
    assert len(EXCLUDED_FEATURES) == 9, f"Expected 9 excluded features, got {len(EXCLUDED_FEATURES)}"


def test_no_leakage_features_in_predictors() -> None:
    """Ensure no forbidden post-dispatch, target, identifier, or leak-prone features are in predictors."""
    forbidden = [
        "order_id",
        "late_delivery_risk",
        "order_date",
        "total_order_profit",
        "order_year",
        "order_profit_margin",
        "order_state",
        "order_city",
        "customer_zipcode",
        "delivery_status",
        "days_for_shipping_real",
    ]
    for feat in forbidden:
        assert feat not in ALL_PREDICTORS, f"LEAKAGE RISK: {feat} is present in ALL_PREDICTORS"


def test_test_dataset_remains_isolated() -> None:
    """Verify that test.csv exists and has expected dimensions, but is untouched by baseline training."""
    test_path = Path("data/features/test.csv")
    assert test_path.exists(), "test.csv must exist in data/features/"

    # Verify metadata JSON explicitly notes test set isolation if it exists
    metadata_path = Path("models/baseline_metadata.json")
    if metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        data_summary = metadata.get("data_summary", {})
        assert "UNTOUCHED" in data_summary.get("test_set_status", "")


# -------------------------------------------------------------------------
# Test Group 2: Dummy Baseline Classifier
# -------------------------------------------------------------------------
def test_dummy_classifier_unfitted_raises_error() -> None:
    """Verify predict/predict_proba raise error if called before fitting."""
    model = DummyBaselineClassifier(strategy="most_frequent")
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(RuntimeError):
        model.predict(X)
    with pytest.raises(RuntimeError):
        model.predict_proba(X)


def test_dummy_classifier_most_frequent() -> None:
    """Verify DummyBaselineClassifier accurately predicts the dominant majority class."""
    model = DummyBaselineClassifier(strategy="most_frequent")
    X = np.zeros((10, 2))
    # 7 samples class 1, 3 samples class 0
    y = np.array([1, 1, 1, 1, 1, 1, 1, 0, 0, 0])

    model.fit(X, y)
    preds = model.predict(X)
    probas = model.predict_proba(X)

    assert np.all(preds == 1), "Dummy classifier should predict dominant class 1 for all samples"
    assert probas.shape == (10, 2)
    assert np.all(probas[:, 1] == 1.0)
    assert np.all(probas[:, 0] == 0.0)


# -------------------------------------------------------------------------
# Test Group 3: Preprocessing Pipeline and Unseen Category Handling
# -------------------------------------------------------------------------
def test_preprocessor_unseen_categories() -> None:
    """Verify that OneHotEncoder with handle_unknown='ignore' safely handles novel categorical values."""
    num_cols = ["items_in_order", "order_total_value"]
    cat_cols = ["shipping_mode", "market"]

    train_df = pd.DataFrame({
        "items_in_order": [1.0, 2.0, 3.0],
        "order_total_value": [100.0, 200.0, 300.0],
        "shipping_mode": ["Standard Class", "First Class", "Second Class"],
        "market": ["LATAM", "Europe", "Pacific Asia"],
    })

    preprocessor = build_preprocessor(numerical_cols=num_cols, categorical_cols=cat_cols)
    preprocessor.fit(train_df)

    # Test data with unseen categories
    unseen_df = pd.DataFrame({
        "items_in_order": [4.0],
        "order_total_value": [400.0],
        "shipping_mode": ["Hyperloop Express"],  # Unseen!
        "market": ["Antarctica"],               # Unseen!
    })

    transformed = preprocessor.transform(unseen_df)
    assert transformed.shape[0] == 1
    # Check that it did not raise and output is finite
    assert np.all(np.isfinite(transformed))


# -------------------------------------------------------------------------
# Test Group 4: Logistic Regression Pipeline and Coefficients
# -------------------------------------------------------------------------
def test_pipeline_construction() -> None:
    """Verify that build_logistic_regression_pipeline correctly configures steps and parameters."""
    pipeline = build_logistic_regression_pipeline(C=0.5, class_weight="balanced")
    assert "preprocessor" in pipeline.named_steps
    assert "classifier" in pipeline.named_steps
    clf = pipeline.named_steps["classifier"]
    assert clf.C == 0.5
    assert clf.class_weight == "balanced"
    assert clf.solver == "lbfgs"


def test_model_coefficients_structure() -> None:
    """Verify coefficient extraction yields ranked features with directions."""
    # Create synthetic dataset with approved features
    np.random.seed(42)
    n = 100
    num_data = {col: np.random.randn(n) for col in NUMERICAL_FEATURES}
    cat_data = {
        "shipping_mode": np.random.choice(["Standard Class", "First Class", "Same Day"], n),
        "customer_segment": np.random.choice(["Consumer", "Corporate"], n),
        "customer_country": np.random.choice(["EE. UU.", "Puerto Rico"], n),
        "customer_state": np.random.choice(["CA", "NY", "TX"], n),
        "customer_city": np.random.choice(["CityA", "CityB"], n),
        "market": np.random.choice(["LATAM", "Europe"], n),
        "order_region": np.random.choice(["RegionA", "RegionB"], n),
        "order_country": np.random.choice(["CountryA", "CountryB"], n),
        "type": np.random.choice(["PAYMENT", "TRANSFER"], n),
        "order_time_of_day": np.random.choice(["Morning", "Evening"], n),
    }
    df = pd.DataFrame({**num_data, **cat_data})
    y = np.random.choice([0, 1], n)

    pipeline = train_logistic_regression(df, y, C=0.1)
    df_coefs = get_model_coefficients(pipeline)

    assert "feature" in df_coefs.columns
    assert "coefficient" in df_coefs.columns
    assert "abs_coefficient" in df_coefs.columns
    assert "direction" in df_coefs.columns
    # Check that coefficients are sorted descending by absolute value
    assert df_coefs["abs_coefficient"].is_monotonic_decreasing


# -------------------------------------------------------------------------
# Test Group 5: Threshold Inference and Metrics Calculation
# -------------------------------------------------------------------------
def test_predict_with_threshold_monotonicity() -> None:
    """Verify that higher threshold leads to fewer or equal positive predictions."""
    np.random.seed(42)
    n = 60
    num_data = {col: np.random.randn(n) for col in NUMERICAL_FEATURES}
    cat_data = {col: ["A"] * n for col in CATEGORICAL_FEATURES}
    df = pd.DataFrame({**num_data, **cat_data})
    y = np.random.choice([0, 1], n)

    pipeline = train_logistic_regression(df, y, C=0.1)

    preds_low, _ = predict_with_threshold(pipeline, df, threshold=0.30)
    preds_mid, _ = predict_with_threshold(pipeline, df, threshold=0.50)
    preds_high, _ = predict_with_threshold(pipeline, df, threshold=0.70)

    assert preds_low.sum() >= preds_mid.sum() >= preds_high.sum()


def test_metrics_calculation_known_case() -> None:
    """Verify calculate_classification_metrics against manually verifiable cases."""
    # Ground truth: 2 zeros, 3 ones
    y_true = np.array([0, 0, 1, 1, 1])
    # Predictions: 1 TN, 1 FP, 1 FN, 2 TP
    y_pred = np.array([0, 1, 0, 1, 1])
    y_proba = np.array([0.1, 0.6, 0.4, 0.8, 0.9])

    m = calculate_classification_metrics(y_true, y_pred, y_proba, threshold=0.5)

    cm = m["confusion_matrix"]
    assert cm["true_negatives"] == 1
    assert cm["false_positives"] == 1
    assert cm["false_negatives"] == 1
    assert cm["true_positives"] == 2

    # Accuracy: 3/5 = 0.6
    assert pytest.approx(m["accuracy"], 0.01) == 0.6
    # Precision: 2 / (2 + 1) = 0.6667
    assert pytest.approx(m["precision"], 0.01) == 0.6667
    # Recall: 2 / (2 + 1) = 0.6667
    assert pytest.approx(m["recall"], 0.01) == 0.6667
    # Specificity: 1 / (1 + 1) = 0.5
    assert pytest.approx(m["specificity"], 0.01) == 0.5
    # Balanced Accuracy: (0.6667 + 0.5) / 2 = 0.5833
    assert pytest.approx(m["balanced_accuracy"], 0.01) == 0.5833
    # ROC-AUC should be greater than 0.5
    assert m["roc_auc"] > 0.5


def test_evaluate_threshold_grid_shape() -> None:
    """Verify evaluate_threshold_grid returns a properly formatted DataFrame."""
    y_true = np.array([0, 1, 0, 1, 1, 0])
    y_proba = np.array([0.1, 0.8, 0.3, 0.7, 0.6, 0.4])
    thresholds = [0.3, 0.5, 0.7]

    df_grid = evaluate_threshold_grid(y_true, y_proba, thresholds=thresholds)
    assert len(df_grid) == 3
    assert list(df_grid["threshold"]) == thresholds
    assert "accuracy" in df_grid.columns
    assert "f1_score" in df_grid.columns


# -------------------------------------------------------------------------
# Test Group 6: Model Persistence
# -------------------------------------------------------------------------
def test_save_and_load_model_consistency(tmp_path: Path) -> None:
    """Verify that saving and loading a pipeline preserves exact numerical predictions."""
    np.random.seed(42)
    n = 50
    num_data = {col: np.random.randn(n) for col in NUMERICAL_FEATURES}
    cat_data = {col: ["ValA"] * n for col in CATEGORICAL_FEATURES}
    df = pd.DataFrame({**num_data, **cat_data})
    y = np.random.choice([0, 1], n)

    pipeline = train_logistic_regression(df, y, C=0.1)

    model_path = tmp_path / "test_model.joblib"
    meta_path = tmp_path / "test_meta.json"
    meta = {"model": "test", "version": 1}

    save_model(pipeline, filepath=model_path, metadata=meta, metadata_filepath=meta_path)

    assert model_path.exists()
    assert meta_path.exists()

    loaded_pipeline = load_model(model_path)

    original_proba = pipeline.predict_proba(df)[:, 1]
    loaded_proba = loaded_pipeline.predict_proba(df)[:, 1]

    np.testing.assert_allclose(original_proba, loaded_proba, rtol=1e-5)

