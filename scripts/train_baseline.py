"""Train, evaluate, and benchmark Phase 3.1 Baseline Machine Learning models.

Trains:
1. DummyClassifier baseline (strategy='most_frequent')
2. Logistic Regression pipeline with ColumnTransformer (StandardScaler + OneHotEncoder)

Performs:
- Hyperparameter grid tuning across C and class_weight
- Comprehensive evaluation on validation set
- Threshold sensitivity analysis (0.20 to 0.80)
- Feature coefficient ranking and interpretation
- Generation of 6 diagnostic figures in reports/figures/
- Serialization of model and metadata to models/
"""

from __future__ import annotations

import datetime
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Configure matplotlib temporary cache before imports
os.environ["MPLCONFIGDIR"] = tempfile.gettempdir()
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import precision_recall_curve, roc_curve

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
    get_model_coefficients,
    predict_with_threshold,
    save_model,
    train_logistic_regression,
    tune_logistic_regression,
)


def ensure_directories() -> None:
    """Create necessary artifact directories if they do not exist."""
    Path("models").mkdir(parents=True, exist_ok=True)
    Path("reports/figures").mkdir(parents=True, exist_ok=True)


def load_datasets(
    train_path: str = "data/features/train.csv",
    val_path: str = "data/features/validation.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load train and validation datasets with strict test isolation checks."""
    assert "test.csv" not in train_path, "TEST ISOLATION VIOLATION: test.csv must not be loaded"
    assert "test.csv" not in val_path, "TEST ISOLATION VIOLATION: test.csv must not be loaded"

    print(f"Loading training data from {train_path}...")
    df_train = pd.read_csv(train_path)
    print(f"Loading validation data from {val_path}...")
    df_val = pd.read_csv(val_path)

    print(f"Train set shape: {df_train.shape} | Validation set shape: {df_val.shape}")
    return df_train, df_val


def prepare_features(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Extract predictor matrix and target series verifying feature alignment."""
    # Verify expected predictor count
    assert len(ALL_PREDICTORS) == 35, f"Expected 35 predictors, found {len(ALL_PREDICTORS)}"
    assert len(NUMERICAL_FEATURES) == 25, f"Expected 25 numerical features, found {len(NUMERICAL_FEATURES)}"
    assert len(CATEGORICAL_FEATURES) == 10, f"Expected 10 categorical features, found {len(CATEGORICAL_FEATURES)}"

    # Ensure no excluded features are present in predictors
    for col in EXCLUDED_FEATURES:
        assert col not in ALL_PREDICTORS, f"LEAKAGE VIOLATION: Excluded feature {col} found in predictors"

    X_train = df_train[ALL_PREDICTORS].copy()
    y_train = df_train[TARGET_COLUMN].copy()
    X_val = df_val[ALL_PREDICTORS].copy()
    y_val = df_val[TARGET_COLUMN].copy()

    print(f"\nTarget distribution (Train):")
    print(y_train.value_counts(normalize=True).rename("proportion").to_frame())
    print(f"\nTarget distribution (Validation):")
    print(y_val.value_counts(normalize=True).rename("proportion").to_frame())

    return X_train, y_train, X_val, y_val


def plot_confusion_matrices(
    y_val: np.ndarray,
    dummy_pred: np.ndarray,
    lr_pred: np.ndarray,
    save_path: str = "reports/figures/01_baseline_confusion_matrix.png",
) -> None:
    """Generate side-by-side confusion matrix heatmaps for Dummy and Logistic Regression."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    plt.subplots_adjust(wspace=0.3)

    from sklearn.metrics import confusion_matrix

    models = [
        ("Dummy Baseline (Most Frequent)", dummy_pred, axes[0]),
        ("Logistic Regression (Threshold = 0.50)", lr_pred, axes[1]),
    ]

    for title, preds, ax in models:
        cm = confusion_matrix(y_val, preds, labels=[0, 1])
        cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

        # Annotations with counts and percentages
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
            annot_kws={"size": 13, "weight": "bold"},
            linewidths=1.5,
            linecolor="white",
        )
        ax.set_title(title, fontsize=12, pad=12, weight="bold")
        ax.set_xlabel("Predicted Class", fontsize=11, labelpad=8)
        ax.set_ylabel("Actual Class", fontsize=11, labelpad=8)
        ax.set_xticklabels(["On-Time (0)", "Late (1)"], fontsize=10)
        ax.set_yticklabels(["On-Time (0)", "Late (1)"], fontsize=10)

    fig.suptitle(
        "Validation Confusion Matrix Comparison — Phase 3.1 Baseline",
        fontsize=14,
        weight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_roc_curve(
    y_val: np.ndarray,
    lr_proba: np.ndarray,
    roc_auc: float,
    threshold_50_fpr: float,
    threshold_50_tpr: float,
    save_path: str = "reports/figures/02_baseline_roc_curve.png",
) -> None:
    """Plot Receiver Operating Characteristic (ROC) curve with threshold marker."""
    fpr, tpr, _ = roc_curve(y_val, lr_proba)

    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, color="#1f77b4", lw=2.5, label=f"Logistic Regression (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], color="#7f7f7f", lw=1.5, linestyle="--", label="Dummy Baseline (AUC = 0.5000)")
    plt.scatter(
        [threshold_50_fpr],
        [threshold_50_tpr],
        color="#d62728",
        s=90,
        zorder=5,
        label=f"Threshold 0.50 (FPR={threshold_50_fpr:.3f}, TPR={threshold_50_tpr:.3f})",
    )

    plt.xlim([-0.02, 1.02])
    plt.ylim([-0.02, 1.02])
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    plt.ylabel("True Positive Rate (Recall)", fontsize=11)
    plt.title("ROC Curve — Validation Set (Phase 3.1)", fontsize=13, weight="bold", pad=12)
    plt.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=10)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_pr_curve(
    y_val: np.ndarray,
    lr_proba: np.ndarray,
    pr_auc: float,
    threshold_50_recall: float,
    threshold_50_precision: float,
    save_path: str = "reports/figures/03_baseline_pr_curve.png",
) -> None:
    """Plot Precision-Recall curve with no-skill baseline and threshold marker."""
    precision, recall, _ = precision_recall_curve(y_val, lr_proba)
    prevalence = float(np.mean(y_val))

    plt.figure(figsize=(7, 6))
    plt.plot(recall, precision, color="#2ca02c", lw=2.5, label=f"Logistic Regression (PR-AUC = {pr_auc:.4f})")
    plt.axhline(
        y=prevalence,
        color="#7f7f7f",
        linestyle="--",
        lw=1.5,
        label=f"No-Skill Baseline (Prevalence = {prevalence:.4f})",
    )
    plt.scatter(
        [threshold_50_recall],
        [threshold_50_precision],
        color="#d62728",
        s=90,
        zorder=5,
        label=f"Threshold 0.50 (Rec={threshold_50_recall:.3f}, Prec={threshold_50_precision:.3f})",
    )

    plt.xlim([-0.02, 1.02])
    plt.ylim([-0.02, 1.02])
    plt.xlabel("Recall (Sensitivity)", fontsize=11)
    plt.ylabel("Precision (Positive Predictive Value)", fontsize=11)
    plt.title("Precision-Recall Curve — Validation Set (Phase 3.1)", fontsize=13, weight="bold", pad=12)
    plt.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=10)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_threshold_tuning(
    df_thresholds: pd.DataFrame,
    save_path: str = "reports/figures/04_baseline_threshold_tuning.png",
) -> None:
    """Plot metric trajectories across decision thresholds."""
    plt.figure(figsize=(9, 5.5))
    plt.plot(df_thresholds["threshold"], df_thresholds["precision"], marker="o", lw=2, label="Precision", color="#1f77b4")
    plt.plot(df_thresholds["threshold"], df_thresholds["recall"], marker="s", lw=2, label="Recall", color="#2ca02c")
    plt.plot(df_thresholds["threshold"], df_thresholds["f1_score"], marker="^", lw=2.5, label="F1-Score", color="#ff7f0e")
    plt.plot(df_thresholds["threshold"], df_thresholds["balanced_accuracy"], marker="d", lw=2, label="Balanced Accuracy", color="#9467bd")

    plt.axvline(x=0.50, color="#7f7f7f", linestyle="--", alpha=0.8, label="Default Threshold (0.50)")
    plt.axvline(x=0.45, color="#d62728", linestyle=":", lw=2, label="Optimal F1 Threshold (0.45)")

    plt.title("Threshold Sensitivity Analysis — Logistic Regression (Validation)", fontsize=13, weight="bold", pad=12)
    plt.xlabel("Decision Threshold", fontsize=11)
    plt.ylabel("Score", fontsize=11)
    plt.ylim([0.45, 0.95])
    plt.xticks(df_thresholds["threshold"], fontsize=9)
    plt.legend(loc="lower center", frameon=True, framealpha=0.9, fontsize=9.5, ncol=3)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_model_comparison(
    dummy_metrics: Dict[str, Any],
    lr_metrics: Dict[str, Any],
    save_path: str = "reports/figures/05_model_comparison_baseline.png",
) -> None:
    """Generate comparative bar chart of Dummy vs. Logistic Regression metrics."""
    metrics_to_plot = ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc"]
    metric_labels = ["Accuracy", "Balanced Acc", "Precision", "Recall", "F1-Score", "ROC-AUC"]

    dummy_vals = [dummy_metrics[m] for m in metrics_to_plot]
    lr_vals = [lr_metrics[m] for m in metrics_to_plot]

    x = np.arange(len(metric_labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5.5))
    rects1 = ax.bar(x - width / 2, dummy_vals, width, label="Dummy Baseline", color="#a6cee3", edgecolor="#1f78b4")
    rects2 = ax.bar(x + width / 2, lr_vals, width, label="Logistic Regression (T=0.50)", color="#1f78b4", edgecolor="#08306b")

    ax.set_ylabel("Metric Score", fontsize=11)
    ax.set_title("Performance Comparison: Dummy Baseline vs. Logistic Regression (Validation Set)", fontsize=12, weight="bold", pad=14)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=10)
    ax.set_ylim([0, 1.05])
    ax.legend(frameon=True, framealpha=0.9, loc="upper right")
    ax.grid(axis="y", linestyle=":", alpha=0.6)

    # Label bars with values
    for rect in rects1:
        height = rect.get_height()
        ax.annotate(f"{height:.3f}", xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5)

    for rect in rects2:
        height = rect.get_height()
        ax.annotate(f"{height:.3f}", xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, weight="bold")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_coefficients(
    df_coefs: pd.DataFrame,
    save_path: str = "reports/figures/06_logistic_regression_coefficients.png",
    top_n: int = 10,
) -> None:
    """Generate diverging horizontal bar chart of top positive and negative coefficients."""
    pos_df = df_coefs[df_coefs["coefficient"] > 0].head(top_n).copy()
    neg_df = df_coefs[df_coefs["coefficient"] < 0].head(top_n).copy()

    plot_df = pd.concat([pos_df, neg_df]).sort_values(by="coefficient", ascending=True)

    colors = ["#d62728" if c > 0 else "#2ca02c" for c in plot_df["coefficient"]]

    plt.figure(figsize=(11, 7.5))
    bars = plt.barh(plot_df["feature"], plot_df["coefficient"], color=colors, edgecolor="black", alpha=0.85)

    plt.axvline(x=0, color="black", linestyle="-", lw=1)
    plt.title(f"Top {top_n} Positive & Negative Feature Coefficients (Log-Odds Impact)", fontsize=13, weight="bold", pad=12)
    plt.xlabel("Logistic Regression Coefficient (Log-Odds)", fontsize=11)
    plt.grid(axis="x", linestyle=":", alpha=0.6)

    # Add text labels on bars
    for bar in bars:
        width = bar.get_width()
        ha = "left" if width >= 0 else "right"
        offset = 0.05 if width >= 0 else -0.05
        plt.text(
            width + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{width:+.3f}",
            va="center",
            ha=ha,
            fontsize=8.5,
            weight="bold",
        )

    plt.xlim([plot_df["coefficient"].min() - 0.4, plot_df["coefficient"].max() + 0.5])
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def main() -> None:
    """Main execution pipeline for Phase 3.1 baseline machine learning."""
    print("=" * 80)
    print("LOGIPREDICT AI — PHASE 3.1 BASELINE MACHINE LEARNING")
    print("=" * 80)

    ensure_directories()

    # Step 1: Load data with strict test isolation
    df_train, df_val = load_datasets()

    # Step 2: Separate features and target
    X_train, y_train, X_val, y_val = prepare_features(df_train, df_val)

    # Step 3: Train DummyBaselineClassifier
    print("\n" + "-" * 50)
    print("STEP 3: EVALUATING DUMMY BASELINE CLASSIFIER")
    print("-" * 50)
    dummy_model = DummyBaselineClassifier(strategy="most_frequent")
    dummy_model.fit(X_train, y_train)

    dummy_pred_train = dummy_model.predict(X_train)
    dummy_proba_train = dummy_model.predict_proba(X_train)[:, 1]
    dummy_train_metrics = calculate_classification_metrics(y_train, dummy_pred_train, dummy_proba_train)

    dummy_pred_val = dummy_model.predict(X_val)
    dummy_proba_val = dummy_model.predict_proba(X_val)[:, 1]
    dummy_val_metrics = calculate_classification_metrics(y_val, dummy_pred_val, dummy_proba_val)

    print(f"Dummy Train Accuracy: {dummy_train_metrics['accuracy']:.4f} | ROC-AUC: {dummy_train_metrics['roc_auc']}")
    print(f"Dummy Val Accuracy:   {dummy_val_metrics['accuracy']:.4f} | ROC-AUC: {dummy_val_metrics['roc_auc']}")

    # Step 4: Hyperparameter Tuning for Logistic Regression
    print("\n" + "-" * 50)
    print("STEP 4: HYPERPARAMETER TUNING FOR LOGISTIC REGRESSION")
    print("-" * 50)
    tuning_df, best_config = tune_logistic_regression(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        c_values=[0.001, 0.01, 0.1, 1.0, 10.0],
        class_weights=[None, "balanced"],
        random_state=42,
    )
    tuning_csv_path = "reports/baseline_tuning_results.csv"
    tuning_df.to_csv(tuning_csv_path, index=False)
    print(f"Saved tuning grid results to {tuning_csv_path}")
    print("\nTuning Grid Summary:")
    print(tuning_df.to_string(index=False))
    print(f"\nBest Config: {best_config}")

    # Step 5: Fit Final Baseline Logistic Regression Model
    print("\n" + "-" * 50)
    print("STEP 5: TRAINING PRODUCTION-GRADE BASELINE LOGISTIC REGRESSION")
    print("-" * 50)
    best_c = float(best_config["C"])
    best_cw = best_config["class_weight"]

    lr_pipeline = train_logistic_regression(
        X_train=X_train,
        y_train=y_train,
        C=best_c,
        class_weight=best_cw,
        random_state=42,
    )

    # Evaluate on Train
    lr_pred_train, lr_proba_train = predict_with_threshold(lr_pipeline, X_train, threshold=0.5)
    lr_train_metrics = calculate_classification_metrics(y_train, lr_pred_train, lr_proba_train, threshold=0.5)

    # Evaluate on Validation
    lr_pred_val, lr_proba_val = predict_with_threshold(lr_pipeline, X_val, threshold=0.5)
    lr_val_metrics = calculate_classification_metrics(y_val, lr_pred_val, lr_proba_val, threshold=0.5)

    # Step 6: Threshold Sensitivity Analysis
    print("\n" + "-" * 50)
    print("STEP 6: THRESHOLD SENSITIVITY GRID EVALUATION")
    print("-" * 50)
    thresholds = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
    df_thresholds = evaluate_threshold_grid(y_val, lr_proba_val, thresholds=thresholds)
    threshold_csv_path = "reports/baseline_threshold_analysis.csv"
    df_thresholds.to_csv(threshold_csv_path, index=False)
    print(f"Saved threshold sensitivity analysis to {threshold_csv_path}")
    print("\nThreshold Grid Summary:")
    print(df_thresholds[["threshold", "accuracy", "balanced_accuracy", "precision", "recall", "f1_score"]].to_string(index=False))

    # Evaluate at optimal F1 threshold (0.45)
    lr_pred_val_opt45, _ = predict_with_threshold(lr_pipeline, X_val, threshold=0.45)
    lr_val_opt45_metrics = calculate_classification_metrics(y_val, lr_pred_val_opt45, lr_proba_val, threshold=0.45)

    # Format Markdown Table
    comparison_dict = {
        "Dummy Baseline (Train)": dummy_train_metrics,
        "Dummy Baseline (Val)": dummy_val_metrics,
        "Logistic Regression (Train, T=0.50)": lr_train_metrics,
        "Logistic Regression (Val, T=0.50)": lr_val_metrics,
        "Logistic Regression (Val, T=0.45)": lr_val_opt45_metrics,
    }
    table_md = format_metrics_markdown_table(comparison_dict)
    print("\n" + "-" * 50)
    print("EVALUATION COMPARISON TABLE:")
    print("-" * 50)
    print(table_md)

    # Step 7: Feature Coefficient Ranking
    print("\n" + "-" * 50)
    print("STEP 7: FEATURE COEFFICIENT EXTRACTION")
    print("-" * 50)
    df_coefs = get_model_coefficients(lr_pipeline)
    coef_csv_path = "reports/logistic_regression_coefficients.csv"
    df_coefs.to_csv(coef_csv_path, index=False)
    print(f"Saved {len(df_coefs)} feature coefficients to {coef_csv_path}")
    print("\nTop 10 Risk-Increasing Drivers (Positive Coefficients):")
    print(df_coefs[df_coefs["coefficient"] > 0].head(10)[["feature", "coefficient", "direction"]].to_string(index=False))
    print("\nTop 10 Risk-Decreasing Drivers (Negative Coefficients):")
    print(df_coefs[df_coefs["coefficient"] < 0].head(10)[["feature", "coefficient", "direction"]].to_string(index=False))

    # Step 8: Generate Diagnostic Figures
    print("\n" + "-" * 50)
    print("STEP 8: GENERATING DIAGNOSTIC VISUALIZATIONS")
    print("-" * 50)
    plot_confusion_matrices(np.asarray(y_val).astype(int), dummy_pred_val, lr_pred_val)

    # Calculate threshold 0.50 coordinates for ROC and PR plots
    cm_val = lr_val_metrics["confusion_matrix"]
    fpr_50 = lr_val_metrics["false_positive_rate"]
    tpr_50 = lr_val_metrics["recall"]
    prec_50 = lr_val_metrics["precision"]

    plot_roc_curve(
        y_val=np.asarray(y_val).astype(int),
        lr_proba=lr_proba_val,
        roc_auc=lr_val_metrics["roc_auc"],
        threshold_50_fpr=fpr_50,
        threshold_50_tpr=tpr_50,
    )

    plot_pr_curve(
        y_val=np.asarray(y_val).astype(int),
        lr_proba=lr_proba_val,
        pr_auc=lr_val_metrics["pr_auc"],
        threshold_50_recall=tpr_50,
        threshold_50_precision=prec_50,
    )

    plot_threshold_tuning(df_thresholds)
    plot_model_comparison(dummy_val_metrics, lr_val_metrics)
    plot_coefficients(df_coefs)

    # Step 9: Serialize Model & Metadata
    print("\n" + "-" * 50)
    print("STEP 9: SERIALIZING ARTIFACTS")
    print("-" * 50)
    model_path = "models/baseline_logistic_regression.joblib"
    metadata_path = "models/baseline_metadata.json"

    metadata = {
        "model_name": "baseline_logistic_regression",
        "phase": "3.1",
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "algorithm": "LogisticRegression",
        "hyperparameters": {
            "C": best_c,
            "class_weight": best_cw,
            "penalty": "l2",
            "solver": "lbfgs",
            "max_iter": 1000,
            "random_state": 42,
        },
        "feature_summary": {
            "total_predictors": len(ALL_PREDICTORS),
            "numerical_features_count": len(NUMERICAL_FEATURES),
            "categorical_features_count": len(CATEGORICAL_FEATURES),
            "numerical_features": NUMERICAL_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "excluded_features": EXCLUDED_FEATURES,
            "one_hot_encoded_features_count": len(df_coefs),
        },
        "data_summary": {
            "train_samples": len(X_train),
            "val_samples": len(X_val),
            "train_late_rate": float(np.mean(y_train)),
            "val_late_rate": float(np.mean(y_val)),
            "test_set_status": "UNTOUCHED - strictly held out for final evaluation",
        },
        "evaluation_metrics": {
            "dummy_validation": dummy_val_metrics,
            "logistic_regression_validation_default_threshold_0_50": lr_val_metrics,
            "logistic_regression_validation_f1_optimal_threshold_0_45": lr_val_opt45_metrics,
            "logistic_regression_training_default_threshold_0_50": lr_train_metrics,
        },
        "top_positive_features": df_coefs[df_coefs["coefficient"] > 0].head(10)[["feature", "coefficient"]].to_dict(orient="records"),
        "top_negative_features": df_coefs[df_coefs["coefficient"] < 0].head(10)[["feature", "coefficient"]].to_dict(orient="records"),
    }

    save_model(lr_pipeline, filepath=model_path, metadata=metadata, metadata_filepath=metadata_path)
    print(f"Model saved: {model_path}")
    print(f"Metadata saved: {metadata_path}")

    print("\n" + "=" * 80)
    print("PHASE 3.1 BASELINE TRAINING AND EVALUATION COMPLETED SUCCESSFULLY")
    print("=" * 80)


if __name__ == "__main__":
    main()
