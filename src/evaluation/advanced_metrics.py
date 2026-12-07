"""Advanced evaluation metrics and diagnostic utilities for Phase 3.2 Model Benchmarking.

Extends the core classification evaluation routines with:
- Probability calibration metrics (Brier score, calibration curve)
- Inference latency measurement (ms per 1,000 samples)
- Constrained threshold optimization:
  * Best F1-score threshold
  * Max Recall threshold subject to Precision >= 0.80
  * Max Precision threshold subject to Recall >= 0.60
- Consolidated model benchmark comparison formatting
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

from src.evaluation.metrics import (
    calculate_classification_metrics,
    evaluate_threshold_grid,
)


def calculate_advanced_metrics(
    y_true: Union[np.ndarray, pd.Series, List[int]],
    y_pred: Union[np.ndarray, pd.Series, List[int]],
    y_proba: Union[np.ndarray, pd.Series, List[float]],
    threshold: float = 0.5,
    train_time_seconds: Optional[float] = None,
    inference_time_seconds: Optional[float] = None,
) -> Dict[str, Any]:
    """Calculate comprehensive evaluation metrics including calibration and timing.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground-truth binary labels (0 or 1).
    y_pred : array-like of shape (n_samples,)
        Predicted binary labels at the specified threshold.
    y_proba : array-like of shape (n_samples,)
        Predicted probabilities for the positive class (1).
    threshold : float, default=0.5
        Classification decision threshold.
    train_time_seconds : Optional[float], optional
        Wall-clock training duration in seconds.
    inference_time_seconds : Optional[float], optional
        Wall-clock validation inference duration in seconds.

    Returns
    -------
    Dict[str, Any]
        Dictionary of comprehensive evaluation metrics.
    """
    y_true_arr = np.asarray(y_true).astype(int)
    y_proba_arr = np.asarray(y_proba).astype(float)

    # Core classification metrics
    base_metrics = calculate_classification_metrics(
        y_true=y_true_arr,
        y_pred=y_pred,
        y_proba=y_proba_arr,
        threshold=threshold,
    )

    # Calibration metric: Brier Score (mean squared error of predicted probabilities)
    brier = float(brier_score_loss(y_true_arr, y_proba_arr))

    # Inference latency normalized to milliseconds per 1,000 samples
    n_samples = len(y_true_arr)
    latency_ms_per_1k = None
    if inference_time_seconds is not None and n_samples > 0:
        latency_ms_per_1k = float((inference_time_seconds / n_samples) * 1000 * 1000)

    advanced: Dict[str, Any] = {
        **base_metrics,
        "brier_score": round(brier, 4),
        "train_time_seconds": round(train_time_seconds, 3) if train_time_seconds is not None else None,
        "inference_time_seconds": round(inference_time_seconds, 4) if inference_time_seconds is not None else None,
        "latency_ms_per_1k": round(latency_ms_per_1k, 2) if latency_ms_per_1k is not None else None,
    }

    return advanced


def find_optimal_thresholds(
    y_true: Union[np.ndarray, pd.Series, List[int]],
    y_proba: Union[np.ndarray, pd.Series, List[float]],
    threshold_grid: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """Identify optimal operating thresholds under various business constraints.

    Evaluates:
    1. Best F1-Score threshold.
    2. Best Recall threshold subject to Precision >= 0.80 (High-Precision Interventions).
    3. Best Precision threshold subject to Recall >= 0.60 (High-Recall Coverage).

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground truth binary labels (0 or 1).
    y_proba : array-like of shape (n_samples,)
        Predicted positive class probabilities.
    threshold_grid : Optional[List[float]], optional
        Array of threshold cutoffs to test. Default: 0.20 to 0.80 by 0.01.

    Returns
    -------
    Dict[str, Any]
        Dictionary with optimal threshold configurations and achieved metrics.
    """
    if threshold_grid is None:
        threshold_grid = [round(t, 2) for t in np.arange(0.20, 0.81, 0.01)]

    df_grid = evaluate_threshold_grid(y_true=y_true, y_proba=y_proba, thresholds=threshold_grid)

    # 1. Best F1-Score
    best_f1_idx = df_grid["f1_score"].idxmax()
    best_f1_row = df_grid.loc[best_f1_idx].to_dict()

    # 2. Best Recall subject to Precision >= 0.80
    prec_80_candidates = df_grid[df_grid["precision"] >= 0.80]
    if not prec_80_candidates.empty:
        best_rec_p80_idx = prec_80_candidates["recall"].idxmax()
        best_rec_p80_row = prec_80_candidates.loc[best_rec_p80_idx].to_dict()
        best_rec_p80_achievable = True
    else:
        best_rec_p80_row = None
        best_rec_p80_achievable = False

    # 3. Best Precision subject to Recall >= 0.60
    rec_60_candidates = df_grid[df_grid["recall"] >= 0.60]
    if not rec_60_candidates.empty:
        best_prec_r60_idx = rec_60_candidates["precision"].idxmax()
        best_prec_r60_row = rec_60_candidates.loc[best_prec_r60_idx].to_dict()
        best_prec_r60_achievable = True
    else:
        best_prec_r60_row = None
        best_prec_r60_achievable = False

    return {
        "best_f1": best_f1_row,
        "best_recall_precision_gte_80": {
            "achievable": best_rec_p80_achievable,
            "metrics": best_rec_p80_row,
        },
        "best_precision_recall_gte_60": {
            "achievable": best_prec_r60_achievable,
            "metrics": best_prec_r60_row,
        },
        "threshold_grid_df": df_grid,
    }


def compute_calibration_curve(
    y_true: Union[np.ndarray, pd.Series, List[int]],
    y_proba: Union[np.ndarray, pd.Series, List[float]],
    n_bins: int = 10,
    strategy: str = "uniform",
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute true vs. predicted probabilities across confidence bins.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground-truth labels.
    y_proba : array-like of shape (n_samples,)
        Predicted probabilities.
    n_bins : int, default=10
        Number of probability buckets.
    strategy : str, default='uniform'
        Binning strategy ('uniform' or 'quantile').

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (prob_true, prob_pred) arrays for calibration plotting.
    """
    y_true_arr = np.asarray(y_true).astype(int)
    y_proba_arr = np.asarray(y_proba).astype(float)
    return calibration_curve(y_true_arr, y_proba_arr, n_bins=n_bins, strategy=strategy)

