"""Execute Phase 3.3 Final Independent Test Evaluation.

Evaluates the frozen CatBoost champion model and Phase 3.1 Logistic Regression baseline
on the held-out chronological test partition (data/features/test.csv).

Generates:
- Comprehensive test metrics comparison (reports/phase_3_3_test_metrics.csv)
- Granular subgroup analysis across shipping modes, customer segments, time of day, and markets (reports/phase_3_3_subgroup_analysis.csv)
- Diagnostic figures (15_final_test_confusion_matrix.png, 16_validation_vs_test_comparison.png, 17_test_roc_curve.png, 18_test_precision_recall_curve.png)
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Configure process environment variables
os.environ["MPLCONFIGDIR"] = tempfile.gettempdir()
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.evaluation.advanced_metrics import calculate_advanced_metrics
from src.models.advanced_models import load_advanced_model
from src.models.logistic_regression import (
    ALL_PREDICTORS,
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    TARGET_COLUMN,
    load_model as load_baseline_model,
)


def ensure_directories() -> None:
    Path("reports/figures").mkdir(parents=True, exist_ok=True)


def load_test_dataset(test_path: str = "data/features/test.csv") -> Tuple[pd.DataFrame, pd.Series]:
    """Load and verify test dataset counts."""
    assert os.path.exists(test_path), f"Test dataset not found at {test_path}"
    df_test = pd.read_csv(test_path)

    # Verify counts
    assert len(df_test) == 13068, f"Expected 13,068 rows, found {len(df_test)}"
    counts = df_test[TARGET_COLUMN].value_counts().to_dict()
    assert counts.get(1) == 7523, f"Expected 7,523 late deliveries, found {counts.get(1)}"
    assert counts.get(0) == 5545, f"Expected 5,545 on-time deliveries, found {counts.get(0)}"

    X_test = df_test[ALL_PREDICTORS].copy()
    y_test = df_test[TARGET_COLUMN].copy()
    return X_test, y_test


def plot_test_confusion_matrices(
    y_test: np.ndarray,
    cb_pred_50: np.ndarray,
    cb_pred_42: np.ndarray,
    lr_pred_50: np.ndarray,
    save_path: str = "reports/figures/15_final_test_confusion_matrix.png",
) -> None:
    """Generate side-by-side confusion matrices on the independent test set."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    plt.subplots_adjust(wspace=0.3)

    models = [
        ("CatBoost Champion (T=0.50)", cb_pred_50, axes[0]),
        ("CatBoost Champion (T=0.42)", cb_pred_42, axes[1]),
        ("Logistic Regression (Baseline, T=0.50)", lr_pred_50, axes[2]),
    ]

    for title, preds, ax in models:
        cm = confusion_matrix(y_test, preds, labels=[0, 1])
        cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
        labels = np.array([
            [f"{cm[0, 0]:,}\n({cm_norm[0, 0]:.1%})", f"{cm[0, 1]:,}\n({cm_norm[0, 1]:.1%})"],
            [f"{cm[1, 0]:,}\n({cm_norm[1, 0]:.1%})", f"{cm[1, 1]:,}\n({cm_norm[1, 1]:.1%})"],
        ])

        sns.heatmap(
            cm,
            annot=labels,
            fmt="",
            cmap="Blues",
            cbar=False,
            ax=ax,
            annot_kws={"size": 12, "weight": "bold"},
            linewidths=1.5,
            linecolor="white",
        )
        ax.set_title(title, fontsize=12, pad=12, weight="bold")
        ax.set_xlabel("Predicted Class", fontsize=11, labelpad=8)
        ax.set_ylabel("Actual Class", fontsize=11, labelpad=8)
        ax.set_xticklabels(["On-Time (0)", "Late (1)"], fontsize=10)
        ax.set_yticklabels(["On-Time (0)", "Late (1)"], fontsize=10)

    fig.suptitle("Final Independent Test Confusion Matrices (N = 13,068)", fontsize=14, weight="bold", y=1.04)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_validation_vs_test_comparison(
    val_metrics: Dict[str, float],
    test_metrics: Dict[str, float],
    save_path: str = "reports/figures/16_validation_vs_test_comparison.png",
) -> None:
    """Plot paired bar chart comparing Validation vs. Test performance for CatBoost."""
    metrics_to_plot = ["roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1", "balanced_accuracy"]
    metric_labels = ["ROC-AUC", "PR-AUC", "Accuracy", "Precision", "Recall", "F1-Score", "Balanced Acc"]

    val_vals = [val_metrics[m] for m in metrics_to_plot]
    test_vals = [test_metrics[m] for m in metrics_to_plot]

    x = np.arange(len(metric_labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(11, 5.5))
    rects1 = ax.bar(x - width / 2, val_vals, width, label="Validation (H1 2017, N=9,876)", color="#4393c3", edgecolor="#2166ac")
    rects2 = ax.bar(x + width / 2, test_vals, width, label="Test Set (H2 2017-H1 2018, N=13,068)", color="#d6604d", edgecolor="#b2182b")

    ax.set_ylabel("Metric Score", fontsize=11)
    ax.set_title("CatBoost Champion: Chronological Validation vs. Final Test Performance", fontsize=13, weight="bold", pad=14)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=10.5)
    ax.set_ylim([0.45, 0.98])
    ax.legend(frameon=True, framealpha=0.9, loc="upper right", fontsize=10)
    ax.grid(axis="y", linestyle=":", alpha=0.6)

    for rect in rects1:
        h = rect.get_height()
        ax.annotate(f"{h:.3f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5)

    for rect in rects2:
        h = rect.get_height()
        ax.annotate(f"{h:.3f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, weight="bold")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_test_roc_curve(
    y_test: np.ndarray,
    cb_proba: np.ndarray,
    lr_proba: np.ndarray,
    cb_auc: float,
    lr_auc: float,
    save_path: str = "reports/figures/17_test_roc_curve.png",
) -> None:
    """Plot ROC curves on the final independent test set."""
    fpr_cb, tpr_cb, _ = roc_curve(y_test, cb_proba)
    fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_proba)

    # Operating point coordinates
    fpr_50 = np.sum((cb_proba >= 0.50) & (y_test == 0)) / np.sum(y_test == 0)
    tpr_50 = np.sum((cb_proba >= 0.50) & (y_test == 1)) / np.sum(y_test == 1)

    fpr_42 = np.sum((cb_proba >= 0.42) & (y_test == 0)) / np.sum(y_test == 0)
    tpr_42 = np.sum((cb_proba >= 0.42) & (y_test == 1)) / np.sum(y_test == 1)

    plt.figure(figsize=(7.5, 6.5))
    plt.plot(fpr_cb, tpr_cb, color="#d62728", lw=2.5, label=f"CatBoost Champion (AUC = {cb_auc:.4f})")
    plt.plot(fpr_lr, tpr_lr, color="#1f77b4", linestyle="--", lw=2.0, label=f"Logistic Regression (AUC = {lr_auc:.4f})")
    plt.plot([0, 1], [0, 1], color="#cccccc", linestyle=":", lw=1.5, label="Random Chance (AUC = 0.5000)")

    plt.scatter([fpr_50], [tpr_50], color="#9467bd", s=85, zorder=5, label=f"CatBoost T=0.50 (FPR={fpr_50:.3f}, TPR={tpr_50:.3f})")
    plt.scatter([fpr_42], [tpr_42], color="#2ca02c", s=85, zorder=5, label=f"CatBoost T=0.42 (FPR={fpr_42:.3f}, TPR={tpr_42:.3f})")

    plt.title("Final Independent Test ROC Curve (N = 13,068)", fontsize=13, weight="bold", pad=12)
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    plt.ylabel("True Positive Rate (Recall)", fontsize=11)
    plt.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=9.5)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_test_pr_curve(
    y_test: np.ndarray,
    cb_proba: np.ndarray,
    lr_proba: np.ndarray,
    cb_pr_auc: float,
    lr_pr_auc: float,
    save_path: str = "reports/figures/18_test_precision_recall_curve.png",
) -> None:
    """Plot Precision-Recall curves on the final independent test set."""
    prec_cb, rec_cb, _ = precision_recall_curve(y_test, cb_proba)
    prec_lr, rec_lr, _ = precision_recall_curve(y_test, lr_proba)
    prevalence = float(np.mean(y_test))

    # Threshold markers
    prec_50 = np.sum((cb_proba >= 0.50) & (y_test == 1)) / np.sum(cb_proba >= 0.50)
    rec_50 = np.sum((cb_proba >= 0.50) & (y_test == 1)) / np.sum(y_test == 1)

    prec_42 = np.sum((cb_proba >= 0.42) & (y_test == 1)) / np.sum(cb_proba >= 0.42)
    rec_42 = np.sum((cb_proba >= 0.42) & (y_test == 1)) / np.sum(y_test == 1)

    plt.figure(figsize=(7.5, 6.5))
    plt.plot(rec_cb, prec_cb, color="#d62728", lw=2.5, label=f"CatBoost Champion (PR-AUC = {cb_pr_auc:.4f})")
    plt.plot(rec_lr, prec_lr, color="#1f77b4", linestyle="--", lw=2.0, label=f"Logistic Regression (PR-AUC = {lr_pr_auc:.4f})")
    plt.axhline(y=prevalence, color="#cccccc", linestyle=":", lw=1.5, label=f"Test Prevalence ({prevalence:.4f})")

    plt.scatter([rec_50], [prec_50], color="#9467bd", s=85, zorder=5, label=f"CatBoost T=0.50 (Prec={prec_50:.3f}, Rec={rec_50:.3f})")
    plt.scatter([rec_42], [prec_42], color="#2ca02c", s=85, zorder=5, label=f"CatBoost T=0.42 (Prec={prec_42:.3f}, Rec={rec_42:.3f})")

    plt.title("Final Independent Test Precision-Recall Curve (N = 13,068)", fontsize=13, weight="bold", pad=12)
    plt.xlabel("Recall", fontsize=11)
    plt.ylabel("Precision", fontsize=11)
    plt.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=9.5)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def evaluate_subgroups(
    df_test: pd.DataFrame,
    y_test: np.ndarray,
    proba: np.ndarray,
    threshold: float = 0.50,
) -> pd.DataFrame:
    """Evaluate performance across demographic and operational subgroups."""
    subgroup_cols = ["shipping_mode", "customer_segment", "order_time_of_day", "market"]
    rows: List[Dict[str, Any]] = []

    y_pred = (proba >= threshold).astype(int)
    total_test = len(df_test)

    for col in subgroup_cols:
        for val, grp in df_test.groupby(col):
            idx = grp.index
            y_sub_true = y_test[idx]
            y_sub_pred = y_pred[idx]
            sub_proba = proba[idx]
            n_sub = len(grp)

            # Metrics
            acc = float(accuracy_score(y_sub_true, y_sub_pred))
            prec = float(precision_score(y_sub_true, y_sub_pred, zero_division=0))
            rec = float(recall_score(y_sub_true, y_sub_pred, zero_division=0))
            f1 = float(f1_score(y_sub_true, y_sub_pred, zero_division=0))
            try:
                auc = float(roc_auc_score(y_sub_true, sub_proba))
            except ValueError:
                auc = None
            brier = float(brier_score_loss(y_sub_true, sub_proba))

            rows.append({
                "subgroup_dimension": col,
                "subgroup_value": str(val),
                "sample_size": n_sub,
                "share_pct": round((n_sub / total_test) * 100, 2),
                "delay_prevalence_pct": round(float(np.mean(y_sub_true)) * 100, 2),
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1_score": round(f1, 4),
                "roc_auc": round(auc, 4) if auc is not None else None,
                "brier_score": round(brier, 4),
            })

    return pd.DataFrame(rows)


def main() -> None:
    print("=" * 80)
    print("PHASE 3.3: FINAL INDEPENDENT TEST EVALUATION")
    print("=" * 80)

    ensure_directories()

    # Step 1: Load and verify test dataset
    X_test, y_test = load_test_dataset()
    y_test_arr = np.asarray(y_test).astype(int)
    print(f"Test dataset loaded and verified: N = {len(X_test):,} orders.")

    # Step 2: Load frozen models
    cb_path = "models/catboost_champion.joblib"
    lr_path = "models/baseline_logistic_regression.joblib"
    cb_model = load_advanced_model(cb_path)
    lr_model = load_baseline_model(lr_path)
    print("Frozen model artifacts loaded successfully.")

    # Step 3: Run Inference & Latency Timing
    t0 = time.perf_counter()
    cb_proba = cb_model.predict_proba(X_test)[:, 1]
    cb_latency_s = time.perf_counter() - t0
    cb_ms_per_1k = (cb_latency_s / len(X_test)) * 1000 * 1000

    t0 = time.perf_counter()
    lr_proba = lr_model.predict_proba(X_test)[:, 1]
    lr_latency_s = time.perf_counter() - t0
    lr_ms_per_1k = (lr_latency_s / len(X_test)) * 1000 * 1000

    # Step 4: Compute Metrics across thresholds
    m_cb_50 = calculate_advanced_metrics(y_test_arr, (cb_proba >= 0.50).astype(int), cb_proba, threshold=0.50, inference_time_seconds=cb_latency_s)
    m_cb_50["model_name"] = "CatBoost Champion (T=0.50)"

    m_cb_42 = calculate_advanced_metrics(y_test_arr, (cb_proba >= 0.42).astype(int), cb_proba, threshold=0.42, inference_time_seconds=cb_latency_s)
    m_cb_42["model_name"] = "CatBoost Champion (T=0.42)"

    m_lr_50 = calculate_advanced_metrics(y_test_arr, (lr_proba >= 0.50).astype(int), lr_proba, threshold=0.50, inference_time_seconds=lr_latency_s)
    m_lr_50["model_name"] = "Logistic Regression Baseline (T=0.50)"

    # Step 5: Format and Save Test Metrics Comparison Table
    test_metrics_list = [m_cb_50, m_cb_42, m_lr_50]
    df_test_metrics = pd.DataFrame(test_metrics_list)
    cols = [
        "model_name", "threshold", "roc_auc", "pr_auc", "accuracy",
        "precision", "recall", "f1", "balanced_accuracy", "brier_score",
        "false_positive_rate", "false_negative_rate", "latency_ms_per_1k"
    ]
    df_test_metrics = df_test_metrics[cols]
    test_metrics_csv = "reports/phase_3_3_test_metrics.csv"
    df_test_metrics.to_csv(test_metrics_csv, index=False)
    print(f"\nSaved test metrics to {test_metrics_csv}")
    print("\nTEST METRICS TABLE:")
    print(df_test_metrics.to_string(index=False))

    # Step 6: Subgroup Analysis
    print("\n" + "-" * 50)
    print("STEP: SUBGROUP EVALUATION")
    print("-" * 50)
    df_test_raw = pd.read_csv("data/features/test.csv")
    df_subgroups = evaluate_subgroups(df_test_raw, y_test_arr, cb_proba, threshold=0.50)
    subgroup_csv = "reports/phase_3_3_subgroup_analysis.csv"
    df_subgroups.to_csv(subgroup_csv, index=False)
    print(f"Saved subgroup analysis to {subgroup_csv}")
    print(df_subgroups.to_string(index=False))

    # Step 7: Diagnostic Visualizations
    print("\n" + "-" * 50)
    print("STEP: GENERATING TEST DIAGNOSTIC FIGURES")
    print("-" * 50)
    plot_test_confusion_matrices(y_test_arr, (cb_proba >= 0.50).astype(int), (cb_proba >= 0.42).astype(int), (lr_proba >= 0.50).astype(int))

    # Validation metrics from phase 3.2 metadata for paired comparison
    meta_path = "models/phase_3_2_benchmark_metadata.json"
    with open(meta_path, "r", encoding="utf-8") as f:
        meta_3_2 = json.load(f)
    val_cb_metrics = meta_3_2["champion_metrics"]
    plot_validation_vs_test_comparison(val_cb_metrics, m_cb_50)

    plot_test_roc_curve(y_test_arr, cb_proba, lr_proba, m_cb_50["roc_auc"], m_lr_50["roc_auc"])
    plot_test_pr_curve(y_test_arr, cb_proba, lr_proba, m_cb_50["pr_auc"], m_lr_50["pr_auc"])

    print("\n" + "=" * 80)
    print("PHASE 3.3 TEST EVALUATION COMPLETED SUCCESSFULLY")
    print("=" * 80)


if __name__ == "__main__":
    main()
