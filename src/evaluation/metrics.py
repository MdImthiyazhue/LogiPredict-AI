"""Evaluation metrics and diagnostic utilities for binary classification.

Provides unified evaluation routines calculating:
- Accuracy, Precision, Recall, F1-score, Balanced Accuracy
- ROC-AUC and PR-AUC (Average Precision)
- Confusion Matrix breakdown (TP, TN, FP, FN)
- Threshold grid analysis for threshold optimization
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def calculate_classification_metrics(
    y_true: Union[np.ndarray, pd.Series, List[int]],
    y_pred: Union[np.ndarray, pd.Series, List[int]],
    y_proba: Optional[Union[np.ndarray, pd.Series, List[float]]] = None,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Calculate comprehensive evaluation metrics for binary classification.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground truth binary labels (0 or 1).
    y_pred : array-like of shape (n_samples,)
        Predicted binary labels (0 or 1).
    y_proba : array-like of shape (n_samples,), optional
        Predicted probability of the positive class (1), by default None.
    threshold : float, optional
        Decision threshold used for generating y_pred, by default 0.5.

    Returns
    -------
    Dict[str, Any]
        Dictionary containing calculated performance metrics and confusion matrix breakdown.
    """
    y_true_arr = np.asarray(y_true).astype(int)
    y_pred_arr = np.asarray(y_pred).astype(int)

    # Confusion matrix elements
    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1]).ravel()
    total_samples = len(y_true_arr)

    # Core rates
    accuracy = float(accuracy_score(y_true_arr, y_pred_arr))
    precision = float(precision_score(y_true_arr, y_pred_arr, zero_division=0))
    recall = float(recall_score(y_true_arr, y_pred_arr, zero_division=0))
    f1 = float(f1_score(y_true_arr, y_pred_arr, zero_division=0))
    balanced_acc = float(balanced_accuracy_score(y_true_arr, y_pred_arr))

    # Error rates
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    # Probability-based metrics (if probabilities provided)
    roc_auc = None
    pr_auc = None
    if y_proba is not None:
        y_proba_arr = np.asarray(y_proba).astype(float)
        # Handle constant probability edge-cases gracefully
        try:
            roc_auc = float(roc_auc_score(y_true_arr, y_proba_arr))
        except ValueError:
            roc_auc = 0.5
        try:
            pr_auc = float(average_precision_score(y_true_arr, y_proba_arr))
        except ValueError:
            pr_auc = float(y_true_arr.mean())

    class_counts = {
        0: int(np.sum(y_true_arr == 0)),
        1: int(np.sum(y_true_arr == 1)),
    }

    metrics: Dict[str, Any] = {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "balanced_accuracy": round(balanced_acc, 4),
        "specificity": round(specificity, 4),
        "false_positive_rate": round(fpr, 4),
        "false_negative_rate": round(fnr, 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "pr_auc": round(pr_auc, 4) if pr_auc is not None else None,
        "threshold": round(threshold, 4),
        "confusion_matrix": {
            "true_positives": int(tp),
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
        },
        "class_distribution": {
            "negative_class_0": class_counts[0],
            "positive_class_1": class_counts[1],
            "total": total_samples,
            "prevalence_rate": round(class_counts[1] / total_samples, 4),
        },
    }

    return metrics


def evaluate_threshold_grid(
    y_true: Union[np.ndarray, pd.Series, List[int]],
    y_proba: Union[np.ndarray, pd.Series, List[float]],
    thresholds: Optional[List[float]] = None,
) -> pd.DataFrame:
    """Evaluate performance across an array of decision thresholds.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground truth binary labels (0 or 1).
    y_proba : array-like of shape (n_samples,)
        Predicted positive class probabilities.
    thresholds : Optional[List[float]], optional
        List of thresholds to evaluate. If None, defaults to 0.20 to 0.80 by 0.05.

    Returns
    -------
    pd.DataFrame
        DataFrame summarizing metrics for each threshold.
    """
    if thresholds is None:
        thresholds = [
            0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
            0.55, 0.60, 0.65, 0.70, 0.75, 0.80,
        ]

    y_true_arr = np.asarray(y_true).astype(int)
    y_proba_arr = np.asarray(y_proba).astype(float)

    rows: List[Dict[str, Any]] = []
    for t in thresholds:
        preds = (y_proba_arr >= t).astype(int)
        m = calculate_classification_metrics(
            y_true=y_true_arr,
            y_pred=preds,
            y_proba=y_proba_arr,
            threshold=t,
        )
        cm = m["confusion_matrix"]
        rows.append({
            "threshold": t,
            "accuracy": m["accuracy"],
            "balanced_accuracy": m["balanced_accuracy"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1_score": m["f1"],
            "specificity": m["specificity"],
            "fpr": m["false_positive_rate"],
            "fnr": m["false_negative_rate"],
            "true_positives": cm["true_positives"],
            "true_negatives": cm["true_negatives"],
            "false_positives": cm["false_positives"],
            "false_negatives": cm["false_negatives"],
        })

    return pd.DataFrame(rows)


def format_metrics_markdown_table(
    metrics_dict: Dict[str, Dict[str, Any]],
) -> str:
    """Format multiple model evaluation summaries into a clean Markdown table.

    Parameters
    ----------
    metrics_dict : Dict[str, Dict[str, Any]]
        Mapping of model_name -> metrics_dictionary.

    Returns
    -------
    str
        Markdown formatted comparison table.
    """
    headers = [
        "Model / Split",
        "Threshold",
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score",
        "Balanced Acc",
        "ROC-AUC",
        "PR-AUC",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join([":---"] + [":---:"] * (len(headers) - 1)) + " |",
    ]

    for model_name, m in metrics_dict.items():
        roc_str = f"{m['roc_auc']:.4f}" if m["roc_auc"] is not None else "N/A"
        pr_str = f"{m['pr_auc']:.4f}" if m["pr_auc"] is not None else "N/A"
        row = [
            f"**{model_name}**",
            f"{m['threshold']:.2f}",
            f"{m['accuracy']:.4f}",
            f"{m['precision']:.4f}",
            f"{m['recall']:.4f}",
            f"{m['f1']:.4f}",
            f"{m['balanced_accuracy']:.4f}",
            roc_str,
            pr_str,
        ]
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)

