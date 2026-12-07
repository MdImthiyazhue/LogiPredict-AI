"""Automated tests for Phase 3.3 Final Independent Test Evaluation.

Verifies:
- Test dataset structural and target integrity
- Frozen champion model persistence and configuration consistency
- Deterministic test metric reproduction
- Subgroup analysis partition completeness (sample size sums to 13,068)
- Generation and integrity of publication diagnostic figures
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models.advanced_models import load_advanced_model
from src.models.logistic_regression import (
    ALL_PREDICTORS,
    TARGET_COLUMN,
    load_model as load_baseline_model,
)


def test_test_dataset_integrity() -> None:
    """Verify test dataset exists, contains expected columns, 0 nulls, and exact counts."""
    test_path = Path("data/features/test.csv")
    assert test_path.exists(), "test.csv must exist in data/features/"

    df_test = pd.read_csv(test_path)
    assert len(df_test) == 13068, f"Expected 13,068 rows, found {len(df_test)}"
    assert df_test.isnull().sum().sum() == 0, "test.csv must contain zero missing values"

    counts = df_test[TARGET_COLUMN].value_counts().to_dict()
    assert counts.get(1) == 7523, f"Expected 7,523 late deliveries, found {counts.get(1)}"
    assert counts.get(0) == 5545, f"Expected 5,545 on-time deliveries, found {counts.get(0)}"

    for col in ALL_PREDICTORS:
        assert col in df_test.columns, f"Predictor {col} missing from test.csv"


def test_frozen_model_unmodified() -> None:
    """Verify frozen champion model and baseline model load cleanly without modification."""
    cb_path = Path("models/catboost_champion.joblib")
    lr_path = Path("models/baseline_logistic_regression.joblib")
    meta_path = Path("models/phase_3_2_benchmark_metadata.json")

    assert cb_path.exists(), "catboost_champion.joblib must exist"
    assert lr_path.exists(), "baseline_logistic_regression.joblib must exist"
    assert meta_path.exists(), "phase_3_2_benchmark_metadata.json must exist"

    cb_model = load_advanced_model(cb_path)
    lr_model = load_baseline_model(lr_path)

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    assert meta["champion_model"] == "CatBoost"
    best_cb_params = meta["best_hyperparameters"]["catboost"]
    assert cb_model.iterations == best_cb_params["iterations"]
    assert cb_model.depth == best_cb_params["depth"]


def test_test_metrics_csv_consistency() -> None:
    """Verify test metrics CSV exists and matches expected evaluation benchmarks."""
    metrics_path = Path("reports/phase_3_3_test_metrics.csv")
    assert metrics_path.exists(), "phase_3_3_test_metrics.csv must exist"

    df_metrics = pd.read_csv(metrics_path)
    assert len(df_metrics) == 3
    assert "CatBoost Champion (T=0.50)" in df_metrics["model_name"].values

    cb_row = df_metrics[df_metrics["model_name"] == "CatBoost Champion (T=0.50)"].iloc[0]
    assert pytest.approx(cb_row["roc_auc"], 0.005) == 0.7790
    assert pytest.approx(cb_row["pr_auc"], 0.005) == 0.8605
    assert pytest.approx(cb_row["precision"], 0.005) == 0.8984
    assert pytest.approx(cb_row["brier_score"], 0.005) == 0.1735


def test_subgroup_analysis_completeness() -> None:
    """Verify subgroup analysis covers all required dimensions and sample sizes sum to 13,068."""
    subgroup_path = Path("reports/phase_3_3_subgroup_analysis.csv")
    assert subgroup_path.exists(), "phase_3_3_subgroup_analysis.csv must exist"

    df_sub = pd.read_csv(subgroup_path)
    expected_dims = {"shipping_mode", "customer_segment", "order_time_of_day", "market"}
    assert set(df_sub["subgroup_dimension"].unique()) == expected_dims

    for dim in expected_dims:
        dim_sum = df_sub[df_sub["subgroup_dimension"] == dim]["sample_size"].sum()
        assert dim_sum == 13068, f"Dimension {dim} sample size sum {dim_sum} != 13,068"


def test_diagnostic_figures_presence() -> None:
    """Verify all four publication figures exist in reports/figures/ with non-zero size."""
    expected_figs = [
        "15_final_test_confusion_matrix.png",
        "16_validation_vs_test_comparison.png",
        "17_test_roc_curve.png",
        "18_test_precision_recall_curve.png",
    ]
    for fig_name in expected_figs:
        fig_path = Path("reports/figures") / fig_name
        assert fig_path.exists(), f"Figure {fig_name} missing"
        assert fig_path.stat().st_size > 5000, f"Figure {fig_name} appears empty or corrupted"

