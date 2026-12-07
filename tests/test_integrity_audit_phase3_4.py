"""Automated tests for Phase 3.4 Model Integrity and Subgroup Sanity Audit.

Verifies:
- Same Day deterministic 12:00 PM cutoff rule and 100% accuracy
- First Class 100% late prevalence and empty negative class
- Standard Class probability ceiling below 0.50 and threshold activation at 0.42
- Baseline Logistic Regression higher recall at threshold 0.50
- Deterministic mapping between shipping mode and scheduled days
- Phase 3.4 audit report presence and key defect coverage
"""

from __future__ import annotations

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


@pytest.fixture(scope="module")
def test_data_and_models():
    """Load test dataset and models once for module tests."""
    df_test = pd.read_csv("data/features/test.csv")
    X_test = df_test[ALL_PREDICTORS]
    y_test = df_test[TARGET_COLUMN].values

    cb_model = load_advanced_model("models/catboost_champion.joblib")
    lr_model = load_baseline_model("models/baseline_logistic_regression.joblib")

    cb_proba = cb_model.predict_proba(X_test)[:, 1]
    lr_proba = lr_model.predict_proba(X_test)[:, 1]

    df_test["cb_proba"] = cb_proba
    df_test["lr_proba"] = lr_proba
    df_test["cb_pred_50"] = (cb_proba >= 0.50).astype(int)
    df_test["cb_pred_42"] = (cb_proba >= 0.42).astype(int)
    df_test["lr_pred_50"] = (lr_proba >= 0.50).astype(int)

    return df_test, y_test


def test_same_day_deterministic_cutoff(test_data_and_models) -> None:
    """Verify Same Day noon cutoff rule in test partition and CatBoost 100% accuracy."""
    df_test, _ = test_data_and_models
    same_day = df_test[df_test["shipping_mode"] == "Same Day"]
    assert len(same_day) == 731

    morning_night = same_day[same_day["order_hour"] < 12]
    afternoon_evening = same_day[same_day["order_hour"] >= 12]

    assert len(morning_night) == 337
    assert len(afternoon_evening) == 394

    # The 12:00 PM cutoff rule
    assert (morning_night["late_delivery_risk"] == 0).all(), "All morning Same Day orders must be on-time"
    assert (afternoon_evening["late_delivery_risk"] == 1).all(), "All afternoon Same Day orders must be late"

    # CatBoost performance on Same Day
    assert (same_day["cb_pred_50"] == same_day["late_delivery_risk"]).all(), "CatBoost must predict Same Day with 100% accuracy"


def test_first_class_all_late(test_data_and_models) -> None:
    """Verify First Class has 100% late prevalence and empty negative class."""
    df_test, _ = test_data_and_models
    fc = df_test[df_test["shipping_mode"] == "First Class"]
    assert len(fc) == 1973

    # All First Class shipments are delayed
    assert (fc["late_delivery_risk"] == 1).all(), "All First Class orders must have late_delivery_risk == 1"
    assert (fc["late_delivery_risk"] == 0).sum() == 0, "First Class negative class must be empty"

    # CatBoost assigns high probabilities
    assert fc["cb_proba"].min() >= 0.99, "First Class predicted probabilities must all be >= 0.99"
    assert (fc["cb_pred_50"] == 1).all(), "All First Class orders must be predicted as positive"


def test_standard_class_probability_ceiling(test_data_and_models) -> None:
    """Verify Standard Class predicted probability ceiling and threshold responses."""
    df_test, _ = test_data_and_models
    std = df_test[df_test["shipping_mode"] == "Standard Class"]
    assert len(std) == 7778

    # Probability ceiling below 0.50
    assert std["cb_proba"].max() < 0.50, f"Max Standard Class probability {std['cb_proba'].max()} must be < 0.50"
    assert (std["cb_pred_50"] == 1).sum() == 0, "Zero Standard Class orders should be predicted late at T=0.50"

    # Threshold activation at 0.42
    pos_42 = (std["cb_pred_42"] == 1).sum()
    assert pos_42 == 915, f"Expected 915 positive predictions at T=0.42, found {pos_42}"

    tp_42 = ((std["late_delivery_risk"] == 1) & (std["cb_pred_42"] == 1)).sum()
    assert tp_42 == 365, f"Expected 365 True Positives at T=0.42, found {tp_42}"


def test_baseline_higher_recall_at_50(test_data_and_models) -> None:
    """Verify Logistic Regression achieves higher recall than CatBoost at T=0.50."""
    df_test, y_test = test_data_and_models

    cb_tp = ((df_test["late_delivery_risk"] == 1) & (df_test["cb_pred_50"] == 1)).sum()
    lr_tp = ((df_test["late_delivery_risk"] == 1) & (df_test["lr_pred_50"] == 1)).sum()

    total_late = (df_test["late_delivery_risk"] == 1).sum()
    assert total_late == 7523

    cb_rec = cb_tp / total_late
    lr_rec = lr_tp / total_late

    assert pytest.approx(cb_rec, 0.0001) == 0.5915
    assert pytest.approx(lr_rec, 0.0001) == 0.5960
    assert lr_tp > cb_tp, f"Logistic Regression TP ({lr_tp}) must exceed CatBoost TP ({cb_tp}) at T=0.50"
    assert lr_tp - cb_tp == 34, f"Logistic Regression should capture exactly 34 more delays than CatBoost"


def test_deterministic_shipping_mode_scheduled_days() -> None:
    """Verify shipping_mode uniquely and deterministically determines days_for_shipment_scheduled."""
    df_test = pd.read_csv("data/features/test.csv")
    mapping = {
        "Same Day": 0,
        "First Class": 1,
        "Second Class": 2,
        "Standard Class": 4,
    }
    for mode, scheduled_days in mapping.items():
        sub = df_test[df_test["shipping_mode"] == mode]
        unique_days = sub["days_for_shipment_scheduled"].unique()
        assert len(unique_days) == 1, f"Mode {mode} has multiple scheduled days: {unique_days}"
        assert unique_days[0] == scheduled_days, f"Mode {mode} scheduled days {unique_days[0]} != {scheduled_days}"


def test_phase_3_4_audit_report_integrity() -> None:
    """Verify that phase_3_4_integrity_audit.md exists and contains required sections."""
    audit_report = Path("reports/phase_3_4_integrity_audit.md")
    assert audit_report.exists(), "phase_3_4_integrity_audit.md must exist in reports/"

    content = audit_report.read_text(encoding="utf-8")
    required_phrases = [
        "PHASE 3.4: FINAL MODEL INTEGRITY AND SUBGROUP SANITY AUDIT REPORT",
        "The 12:00 PM Cutoff Phenomenon",
        "Deterministic Lateness & Degenerate Metric Spaces",
        "Standard Class Subgroup: Uniform Transit Days",
        "The Mechanical Target Rule",
        "Comprehensive Defect & Correction Log",
        "DEF-01",
        "DEF-06",
        "Benchmark Rule Exploitation Verified",
    ]
    for phrase in required_phrases:
        assert phrase in content, f"Audit report missing expected phrase: '{phrase}'"

