"""Integration tests for master Phase 2 pipeline execution."""

from pathlib import Path
import json
import pytest
import pandas as pd

from src.pipeline import run_phase2_pipeline


def test_run_phase2_pipeline_execution():
    """Verify end-to-end execution of master Phase 2 pipeline."""
    # Ensure cleaned shipments exists
    cleaned_path = Path("data/processed/cleaned_shipments.csv")
    if not cleaned_path.exists():
        pytest.skip("data/processed/cleaned_shipments.csv not found.")

    pipeline_summary = run_phase2_pipeline()

    assert pipeline_summary["order_records"] == 62894
    assert pipeline_summary["consistency_stats"]["inconsistent_order_count"] == 0
    assert pipeline_summary["predictor_count"] == 42

    # Check generated files
    assert Path("data/processed/order_level_shipments.csv").exists()
    assert Path("data/features/train.csv").exists()
    assert Path("data/features/validation.csv").exists()
    assert Path("data/features/test.csv").exists()
    assert Path("data/features/split_summary.json").exists()
    assert Path("reports/aggregation_report.md").exists()
    assert Path("reports/feature_engineering_report.md").exists()
    assert Path("reports/validation_report.md").exists()
    assert Path("reports/pipeline_report.md").exists()

    # Check split summary JSON
    with open("data/features/split_summary.json", "r", encoding="utf-8") as f:
        splits = json.load(f)

    assert splits["total_orders"] == 62894
    assert splits["splits"]["train"]["order_count"] == 39950
    assert splits["splits"]["validation"]["order_count"] == 9876
    assert splits["splits"]["test"]["order_count"] == 13068

