"""Train, optimize, benchmark, and explain Phase 3.2 Advanced Machine Learning models.

Models evaluated:
1. Baseline Logistic Regression (loaded from Phase 3.1)
2. Random Forest Classifier
3. XGBoost Classifier
4. LightGBM Classifier
5. CatBoost Classifier

Generates:
- Comprehensive cross-model comparison table (metrics, timing, Brier score)
- Constrained threshold optimization
- SHAP explainability for champion model
- 8 diagnostic visualization figures in reports/figures/
- Serialized champion models and benchmark metadata in models/
"""

from __future__ import annotations

import datetime
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Configure process environment variables
os.environ["MPLCONFIGDIR"] = tempfile.gettempdir()
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.metrics import precision_recall_curve, roc_curve

from src.evaluation.advanced_metrics import (
    calculate_advanced_metrics,
    compute_calibration_curve,
    find_optimal_thresholds,
)
from src.evaluation.metrics import evaluate_threshold_grid
from src.models.advanced_models import (
    CatBoostModelWrapper,
    get_feature_importances,
    save_advanced_model,
    tune_catboost,
    tune_lightgbm,
    tune_random_forest,
    tune_xgboost,
)
from src.models.logistic_regression import (
    ALL_PREDICTORS,
    CATEGORICAL_FEATURES,
    EXCLUDED_FEATURES,
    NUMERICAL_FEATURES,
    TARGET_COLUMN,
    load_model as load_baseline_model,
)


def ensure_directories() -> None:
    """Ensure output directories exist."""
    Path("models").mkdir(parents=True, exist_ok=True)
    Path("reports/figures").mkdir(parents=True, exist_ok=True)


def load_datasets(
    train_path: str = "data/features/train.csv",
    val_path: str = "data/features/validation.csv",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load train and validation datasets verifying strict test isolation."""
    assert "test.csv" not in train_path, "TEST ISOLATION VIOLATION: test.csv must not be loaded"
    assert "test.csv" not in val_path, "TEST ISOLATION VIOLATION: test.csv must not be loaded"

    print(f"Loading training data from {train_path}...")
    df_train = pd.read_csv(train_path)
    print(f"Loading validation data from {val_path}...")
    df_val = pd.read_csv(val_path)

    print(f"Train shape: {df_train.shape} | Validation shape: {df_val.shape}")
    return df_train, df_val


def prepare_features(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Extract 35 approved features verifying absence of leakage columns."""
    assert len(ALL_PREDICTORS) == 35, f"Expected 35 predictors, got {len(ALL_PREDICTORS)}"
    for col in EXCLUDED_FEATURES:
        assert col not in ALL_PREDICTORS, f"LEAKAGE VIOLATION: Excluded feature {col} found in predictors"

    X_train = df_train[ALL_PREDICTORS].copy()
    y_train = df_train[TARGET_COLUMN].copy()
    X_val = df_val[ALL_PREDICTORS].copy()
    y_val = df_val[TARGET_COLUMN].copy()

    return X_train, y_train, X_val, y_val


def evaluate_model_pipeline(
    name: str,
    model: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    train_duration: float,
    threshold: float = 0.50,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """Perform benchmark evaluation measuring inference timing and calibration."""
    # Measure inference timing on full validation partition
    t_start = time.perf_counter()
    y_proba = model.predict_proba(X_val)[:, 1]
    inference_duration = time.perf_counter() - t_start

    y_pred = (y_proba >= threshold).astype(int)

    metrics = calculate_advanced_metrics(
        y_true=y_val,
        y_pred=y_pred,
        y_proba=y_proba,
        threshold=threshold,
        train_time_seconds=train_duration,
        inference_time_seconds=inference_duration,
    )
    metrics["model_name"] = name

    return metrics, y_pred, y_proba


# -----------------------------------------------------------------------------
# Publication Diagnostic Visualizations
# -----------------------------------------------------------------------------
def plot_roc_comparison(
    roc_data: Dict[str, Tuple[np.ndarray, float]],
    y_val: np.ndarray,
    save_path: str = "reports/figures/07_advanced_model_comparison_roc.png",
) -> None:
    """Plot multi-model validation ROC curves."""
    plt.figure(figsize=(8, 6.5))
    colors = {
        "Logistic Regression (Baseline)": "#7f7f7f",
        "Random Forest": "#1f77b4",
        "XGBoost": "#ff7f0e",
        "LightGBM": "#2ca02c",
        "CatBoost": "#d62728",
    }
    linestyles = {
        "Logistic Regression (Baseline)": "--",
        "Random Forest": "-",
        "XGBoost": "-",
        "LightGBM": "-",
        "CatBoost": "-",
    }

    for name, (proba, auc_score) in roc_data.items():
        fpr, tpr, _ = roc_curve(y_val, proba)
        plt.plot(
            fpr,
            tpr,
            label=f"{name} (AUC = {auc_score:.4f})",
            color=colors.get(name, None),
            linestyle=linestyles.get(name, "-"),
            lw=2.2 if "Baseline" not in name else 1.8,
        )

    plt.plot([0, 1], [0, 1], color="#cccccc", linestyle=":", lw=1.5, label="Random Chance (AUC = 0.5000)")
    plt.title("ROC Curve Benchmark — Phase 3.2 Advanced Models (Validation)", fontsize=13, weight="bold", pad=12)
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    plt.ylabel("True Positive Rate (Recall)", fontsize=11)
    plt.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=9.5)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_pr_comparison(
    pr_data: Dict[str, Tuple[np.ndarray, float]],
    y_val: np.ndarray,
    save_path: str = "reports/figures/08_advanced_model_comparison_pr.png",
) -> None:
    """Plot multi-model validation Precision-Recall curves."""
    prevalence = float(np.mean(y_val))
    plt.figure(figsize=(8, 6.5))
    colors = {
        "Logistic Regression (Baseline)": "#7f7f7f",
        "Random Forest": "#1f77b4",
        "XGBoost": "#ff7f0e",
        "LightGBM": "#2ca02c",
        "CatBoost": "#d62728",
    }
    linestyles = {
        "Logistic Regression (Baseline)": "--",
        "Random Forest": "-",
        "XGBoost": "-",
        "LightGBM": "-",
        "CatBoost": "-",
    }

    for name, (proba, pr_auc_score) in pr_data.items():
        prec, rec, _ = precision_recall_curve(y_val, proba)
        plt.plot(
            rec,
            prec,
            label=f"{name} (PR-AUC = {pr_auc_score:.4f})",
            color=colors.get(name, None),
            linestyle=linestyles.get(name, "-"),
            lw=2.2 if "Baseline" not in name else 1.8,
        )

    plt.axhline(y=prevalence, color="#cccccc", linestyle=":", lw=1.5, label=f"No-Skill Baseline ({prevalence:.4f})")
    plt.title("Precision-Recall Benchmark — Phase 3.2 Advanced Models (Validation)", fontsize=13, weight="bold", pad=12)
    plt.xlabel("Recall", fontsize=11)
    plt.ylabel("Precision", fontsize=11)
    plt.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=9.5)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_metrics_benchmark_bars(
    df_comp: pd.DataFrame,
    save_path: str = "reports/figures/09_advanced_models_metrics_benchmark.png",
) -> None:
    """Grouped bar chart comparing key performance metrics across all models."""
    metrics = ["roc_auc", "pr_auc", "f1", "accuracy", "balanced_accuracy"]
    labels = ["ROC-AUC", "PR-AUC", "F1-Score", "Accuracy", "Balanced Acc"]

    df_plot = df_comp.set_index("model_name")[metrics]

    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(metrics))
    width = 0.15
    models = df_plot.index.tolist()

    for i, model_name in enumerate(models):
        vals = df_plot.loc[model_name].values
        offset = (i - len(models) / 2 + 0.5) * width
        rects = ax.bar(x + offset, vals, width, label=model_name)

    ax.set_ylabel("Metric Score", fontsize=11)
    ax.set_title("Comprehensive Performance Benchmark (Validation Set, T=0.50)", fontsize=13, weight="bold", pad=14)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.5)
    ax.set_ylim([0.45, 0.95])
    ax.legend(frameon=True, framealpha=0.95, loc="lower right", fontsize=9.5)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_confusion_matrices(
    preds_dict: Dict[str, np.ndarray],
    y_val: np.ndarray,
    save_path: str = "reports/figures/10_advanced_models_confusion_matrices.png",
) -> None:
    """Plot confusion matrices for all benchmarked models."""
    fig, axes = plt.subplots(1, 5, figsize=(22, 4.5))
    from sklearn.metrics import confusion_matrix

    for i, (name, preds) in enumerate(preds_dict.items()):
        cm = confusion_matrix(y_val, preds, labels=[0, 1])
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
            ax=axes[i],
            annot_kws={"size": 11, "weight": "bold"},
            linewidths=1.2,
            linecolor="white",
        )
        axes[i].set_title(name.replace(" ", "\n"), fontsize=10.5, pad=10, weight="bold")
        axes[i].set_xlabel("Predicted Class", fontsize=10)
        if i == 0:
            axes[i].set_ylabel("Actual Class", fontsize=10)
            axes[i].set_yticklabels(["On-Time (0)", "Late (1)"])
        else:
            axes[i].set_ylabel("")
            axes[i].set_yticks([])
        axes[i].set_xticklabels(["0", "1"])

    fig.suptitle("Validation Confusion Matrix Benchmark (T=0.50)", fontsize=14, weight="bold", y=1.05)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_threshold_tuning_champion(
    df_thresh: pd.DataFrame,
    champion_name: str,
    optimal_configs: Dict[str, Any],
    save_path: str = "reports/figures/11_advanced_threshold_tuning_champion.png",
) -> None:
    """Plot threshold sensitivity curves for the winning model."""
    plt.figure(figsize=(9, 5.5))
    plt.plot(df_thresh["threshold"], df_thresh["precision"], marker="o", lw=2, label="Precision", color="#1f77b4")
    plt.plot(df_thresh["threshold"], df_thresh["recall"], marker="s", lw=2, label="Recall", color="#2ca02c")
    plt.plot(df_thresh["threshold"], df_thresh["f1_score"], marker="^", lw=2.5, label="F1-Score", color="#ff7f0e")
    plt.plot(df_thresh["threshold"], df_thresh["balanced_accuracy"], marker="d", lw=2, label="Balanced Accuracy", color="#9467bd")

    best_f1_t = optimal_configs["best_f1"]["threshold"]
    plt.axvline(x=0.50, color="#7f7f7f", linestyle="--", alpha=0.8, label="Default (0.50)")
    plt.axvline(x=best_f1_t, color="#d62728", linestyle=":", lw=2, label=f"Optimal F1 ({best_f1_t:.2f})")

    p80_dict = optimal_configs["best_recall_precision_gte_80"]
    if p80_dict["achievable"]:
        p80_t = p80_dict["metrics"]["threshold"]
        plt.axvline(x=p80_t, color="#17becf", linestyle="-.", lw=1.8, label=f"Precision>=80% ({p80_t:.2f})")

    plt.title(f"Threshold Optimization — Champion Model: {champion_name} (Validation)", fontsize=13, weight="bold", pad=12)
    plt.xlabel("Decision Threshold", fontsize=11)
    plt.ylabel("Score", fontsize=11)
    plt.ylim([0.45, 0.95])
    plt.legend(loc="lower center", frameon=True, framealpha=0.9, fontsize=9.5, ncol=3)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def plot_calibration_curves(
    proba_dict: Dict[str, np.ndarray],
    y_val: np.ndarray,
    save_path: str = "reports/figures/12_advanced_calibration_curves.png",
) -> None:
    """Plot calibration curves (reliability diagram) for all models."""
    plt.figure(figsize=(8, 6.5))
    colors = {
        "Logistic Regression (Baseline)": "#7f7f7f",
        "Random Forest": "#1f77b4",
        "XGBoost": "#ff7f0e",
        "LightGBM": "#2ca02c",
        "CatBoost": "#d62728",
    }

    for name, proba in proba_dict.items():
        prob_true, prob_pred = compute_calibration_curve(y_val, proba, n_bins=10)
        plt.plot(
            prob_pred,
            prob_true,
            marker="o",
            label=name,
            color=colors.get(name, None),
            lw=2.0 if "Baseline" not in name else 1.5,
        )

    plt.plot([0, 1], [0, 1], color="#cccccc", linestyle="--", lw=1.5, label="Perfect Calibration")
    plt.title("Reliability Diagram — Probability Calibration Benchmark", fontsize=13, weight="bold", pad=12)
    plt.xlabel("Mean Predicted Probability", fontsize=11)
    plt.ylabel("Fraction of Positives (Empirical Probability)", fontsize=11)
    plt.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=9.5)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


def generate_shap_explainability(
    champion_name: str,
    champion_model: Any,
    X_val: pd.DataFrame,
    feature_names: List[str],
) -> pd.DataFrame:
    """Compute TreeSHAP values and generate summary and dependence plots."""
    print("\n" + "-" * 50)
    print("STEP: GENERATING SHAP EXPLAINABILITY FOR CHAMPION MODEL")
    print("-" * 50)

    # Use a stratified representative sample of 600 validation observations for fast, exact TreeSHAP
    np.random.seed(42)
    sample_indices = np.random.choice(len(X_val), size=min(600, len(X_val)), replace=False)
    X_sample = X_val.iloc[sample_indices].copy()

    # Determine underlying tree model and preprocessed feature matrix
    if isinstance(champion_model, CatBoostModelWrapper):
        raw_model = champion_model.model_
        X_eval = champion_model._prepare_data(X_sample)
        explainer = shap.TreeExplainer(raw_model)
        shap_values = explainer(X_eval)
        vals = shap_values.values
        eval_features = X_eval.columns.tolist()
        data_matrix = X_eval
    else:
        # Pipeline model (LGBM, XGBoost, or Random Forest)
        preprocessor = champion_model.named_steps["preprocessor"]
        classifier = champion_model.named_steps["classifier"]
        X_trans = preprocessor.transform(X_sample)
        # Convert to DataFrame with feature names
        X_trans_df = pd.DataFrame(X_trans, columns=feature_names)
        explainer = shap.TreeExplainer(classifier)
        shap_values = explainer(X_trans_df)
        if len(shap_values.values.shape) == 3:  # Binary classification with (N, M, 2)
            vals = shap_values.values[:, :, 1]
            shap_obj = shap_values[:, :, 1]
        else:
            vals = shap_values.values
            shap_obj = shap_values
        eval_features = feature_names
        data_matrix = X_trans_df

    # 1. Mean absolute SHAP importance
    mean_abs_shap = np.mean(np.abs(vals), axis=0)
    df_shap_imp = pd.DataFrame({
        "feature": eval_features,
        "mean_abs_shap": mean_abs_shap,
    }).sort_values(by="mean_abs_shap", ascending=False).reset_index(drop=True)

    shap_csv_path = "reports/champion_feature_importance.csv"
    df_shap_imp.to_csv(shap_csv_path, index=False)
    print(f"Saved feature importance to {shap_csv_path}")

    # 2. SHAP Summary Plot
    plt.figure(figsize=(10, 7.5))
    shap.summary_plot(
        vals,
        data_matrix,
        feature_names=eval_features,
        max_display=15,
        show=False,
    )
    plt.title(f"SHAP Summary (Feature Impact on Delay Log-Odds) — {champion_name}", fontsize=12, weight="bold", pad=12)
    plt.tight_layout()
    shap_summary_path = "reports/figures/13_champion_shap_summary.png"
    plt.savefig(shap_summary_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {shap_summary_path}")

    # 3. SHAP Dependence Plot for top numerical/predictive feature
    top_feature = df_shap_imp.iloc[0]["feature"]
    top_feature_idx = eval_features.index(top_feature)

    plt.figure(figsize=(8, 5.5))
    shap.dependence_plot(
        top_feature_idx,
        vals,
        data_matrix.values if hasattr(data_matrix, "values") else data_matrix,
        feature_names=eval_features,
        show=False,
    )
    plt.title(f"SHAP Dependence Plot: {top_feature} — {champion_name}", fontsize=12, weight="bold", pad=12)
    plt.tight_layout()
    shap_dep_path = "reports/figures/14_champion_shap_dependence.png"
    plt.savefig(shap_dep_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {shap_dep_path}")

    return df_shap_imp


def main() -> None:
    """Main execution pipeline for Phase 3.2 Advanced Model Benchmarking."""
    print("=" * 80)
    print("LOGIPREDICT AI — PHASE 3.2 ADVANCED MODEL BENCHMARKING")
    print("=" * 80)

    ensure_directories()

    # Step 1: Load data with strict test isolation
    df_train, df_val = load_datasets()
    X_train, y_train, X_val, y_val = prepare_features(df_train, df_val)
    y_val_arr = np.asarray(y_val).astype(int)

    all_models: Dict[str, Any] = {}
    metrics_list: List[Dict[str, Any]] = []
    preds_dict: Dict[str, np.ndarray] = {}
    proba_dict: Dict[str, np.ndarray] = {}
    roc_dict: Dict[str, Tuple[np.ndarray, float]] = {}
    pr_dict: Dict[str, Tuple[np.ndarray, float]] = {}

    # Step 2: Evaluate Phase 3.1 Logistic Regression Baseline
    print("\n" + "-" * 50)
    print("EVALUATING PHASE 3.1 LOGISTIC REGRESSION BASELINE")
    print("-" * 50)
    baseline_path = "models/baseline_logistic_regression.joblib"
    lr_baseline = load_baseline_model(baseline_path)

    # Evaluate baseline
    lr_metrics, lr_pred, lr_proba = evaluate_model_pipeline(
        name="Logistic Regression (Baseline)",
        model=lr_baseline,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        train_duration=2.45,  # Measured during Phase 3.1
        threshold=0.50,
    )
    all_models["Logistic Regression (Baseline)"] = lr_baseline
    metrics_list.append(lr_metrics)
    preds_dict["Logistic Regression (Baseline)"] = lr_pred
    proba_dict["Logistic Regression (Baseline)"] = lr_proba
    roc_dict["Logistic Regression (Baseline)"] = (lr_proba, lr_metrics["roc_auc"])
    pr_dict["Logistic Regression (Baseline)"] = (lr_proba, lr_metrics["pr_auc"])
    print(f"Baseline Validation ROC-AUC: {lr_metrics['roc_auc']:.4f} | PR-AUC: {lr_metrics['pr_auc']:.4f} | F1: {lr_metrics['f1']:.4f}")

    # Step 3: Train & Tune Random Forest
    print("\n" + "-" * 50)
    print("TRAINING & TUNING: RANDOM FOREST CLASSIFIER")
    print("-" * 50)
    t0 = time.perf_counter()
    rf_best_params, rf_pipeline = tune_random_forest(X_train, y_train, X_val, y_val, n_trials=8, random_state=42)
    rf_train_time = time.perf_counter() - t0
    print(f"Random Forest Best Params: {rf_best_params} (Time: {rf_train_time:.2f}s)")

    rf_metrics, rf_pred, rf_proba = evaluate_model_pipeline(
        name="Random Forest",
        model=rf_pipeline,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        train_duration=rf_train_time,
        threshold=0.50,
    )
    all_models["Random Forest"] = rf_pipeline
    metrics_list.append(rf_metrics)
    preds_dict["Random Forest"] = rf_pred
    proba_dict["Random Forest"] = rf_proba
    roc_dict["Random Forest"] = (rf_proba, rf_metrics["roc_auc"])
    pr_dict["Random Forest"] = (rf_proba, rf_metrics["pr_auc"])
    print(f"RF Validation ROC-AUC: {rf_metrics['roc_auc']:.4f} | PR-AUC: {rf_metrics['pr_auc']:.4f} | F1: {rf_metrics['f1']:.4f}")

    # Step 4: Train & Tune XGBoost
    print("\n" + "-" * 50)
    print("TRAINING & TUNING: XGBOOST CLASSIFIER")
    print("-" * 50)
    t0 = time.perf_counter()
    xgb_best_params, xgb_pipeline = tune_xgboost(X_train, y_train, X_val, y_val, n_trials=10, random_state=42)
    xgb_train_time = time.perf_counter() - t0
    print(f"XGBoost Best Params: {xgb_best_params} (Time: {xgb_train_time:.2f}s)")

    xgb_metrics, xgb_pred, xgb_proba = evaluate_model_pipeline(
        name="XGBoost",
        model=xgb_pipeline,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        train_duration=xgb_train_time,
        threshold=0.50,
    )
    all_models["XGBoost"] = xgb_pipeline
    metrics_list.append(xgb_metrics)
    preds_dict["XGBoost"] = xgb_pred
    proba_dict["XGBoost"] = xgb_proba
    roc_dict["XGBoost"] = (xgb_proba, xgb_metrics["roc_auc"])
    pr_dict["XGBoost"] = (xgb_proba, xgb_metrics["pr_auc"])
    print(f"XGBoost Validation ROC-AUC: {xgb_metrics['roc_auc']:.4f} | PR-AUC: {xgb_metrics['pr_auc']:.4f} | F1: {xgb_metrics['f1']:.4f}")

    # Step 5: Train & Tune LightGBM
    print("\n" + "-" * 50)
    print("TRAINING & TUNING: LIGHTGBM CLASSIFIER")
    print("-" * 50)
    t0 = time.perf_counter()
    lgb_best_params, lgb_pipeline = tune_lightgbm(X_train, y_train, X_val, y_val, n_trials=10, random_state=42)
    lgb_train_time = time.perf_counter() - t0
    print(f"LightGBM Best Params: {lgb_best_params} (Time: {lgb_train_time:.2f}s)")

    lgb_metrics, lgb_pred, lgb_proba = evaluate_model_pipeline(
        name="LightGBM",
        model=lgb_pipeline,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        train_duration=lgb_train_time,
        threshold=0.50,
    )
    all_models["LightGBM"] = lgb_pipeline
    metrics_list.append(lgb_metrics)
    preds_dict["LightGBM"] = lgb_pred
    proba_dict["LightGBM"] = lgb_proba
    roc_dict["LightGBM"] = (lgb_proba, lgb_metrics["roc_auc"])
    pr_dict["LightGBM"] = (lgb_proba, lgb_metrics["pr_auc"])
    print(f"LightGBM Validation ROC-AUC: {lgb_metrics['roc_auc']:.4f} | PR-AUC: {lgb_metrics['pr_auc']:.4f} | F1: {lgb_metrics['f1']:.4f}")

    # Step 6: Train & Tune CatBoost
    print("\n" + "-" * 50)
    print("TRAINING & TUNING: CATBOOST CLASSIFIER")
    print("-" * 50)
    t0 = time.perf_counter()
    cb_best_params, cb_model = tune_catboost(X_train, y_train, X_val, y_val, n_trials=8, random_state=42)
    cb_train_time = time.perf_counter() - t0
    print(f"CatBoost Best Params: {cb_best_params} (Time: {cb_train_time:.2f}s)")

    cb_metrics, cb_pred, cb_proba = evaluate_model_pipeline(
        name="CatBoost",
        model=cb_model,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        train_duration=cb_train_time,
        threshold=0.50,
    )
    all_models["CatBoost"] = cb_model
    metrics_list.append(cb_metrics)
    preds_dict["CatBoost"] = cb_pred
    proba_dict["CatBoost"] = cb_proba
    roc_dict["CatBoost"] = (cb_proba, cb_metrics["roc_auc"])
    pr_dict["CatBoost"] = (cb_proba, cb_metrics["pr_auc"])
    print(f"CatBoost Validation ROC-AUC: {cb_metrics['roc_auc']:.4f} | PR-AUC: {cb_metrics['pr_auc']:.4f} | F1: {cb_metrics['f1']:.4f}")

    # Step 7: Create Benchmark Comparison Table
    df_comparison = pd.DataFrame(metrics_list)
    cols_order = [
        "model_name", "roc_auc", "pr_auc", "f1", "accuracy",
        "precision", "recall", "balanced_accuracy", "brier_score",
        "train_time_seconds", "latency_ms_per_1k"
    ]
    df_comparison = df_comparison[cols_order].sort_values(by="roc_auc", ascending=False).reset_index(drop=True)

    comp_csv_path = "reports/phase_3_2_model_comparison.csv"
    df_comparison.to_csv(comp_csv_path, index=False)
    print("\n" + "=" * 80)
    print("PHASE 3.2 ADVANCED MODEL BENCHMARK RESULTS")
    print("=" * 80)
    print(df_comparison.to_string(index=False))

    # Identify Champion Model
    champion_name = df_comparison.iloc[0]["model_name"]
    champion_model = all_models[champion_name]
    champion_proba = proba_dict[champion_name]
    print(f"\nCHAMPION MODEL SELECTED: {champion_name} (ROC-AUC: {df_comparison.iloc[0]['roc_auc']:.4f}, PR-AUC: {df_comparison.iloc[0]['pr_auc']:.4f})")

    # Step 8: Constrained Threshold Optimization for Champion Model
    print("\n" + "-" * 50)
    print(f"STEP: CONSTRAINED THRESHOLD OPTIMIZATION FOR {champion_name}")
    print("-" * 50)
    optimal_configs = find_optimal_thresholds(y_val, champion_proba)
    df_threshold_grid = optimal_configs["threshold_grid_df"]

    thresh_csv_path = "reports/phase_3_2_threshold_analysis.csv"
    df_threshold_grid.to_csv(thresh_csv_path, index=False)
    print(f"Saved threshold sweep to {thresh_csv_path}")

    best_f1_cfg = optimal_configs["best_f1"]
    print(f"1. Best F1-Score: {best_f1_cfg['f1_score']:.4f} at Threshold {best_f1_cfg['threshold']:.2f} (Prec: {best_f1_cfg['precision']:.4f}, Rec: {best_f1_cfg['recall']:.4f})")

    p80_cfg = optimal_configs["best_recall_precision_gte_80"]
    if p80_cfg["achievable"]:
        m = p80_cfg["metrics"]
        print(f"2. Best Recall with Precision >= 80%: Recall {m['recall']:.4f} at Threshold {m['threshold']:.2f} (Prec: {m['precision']:.4f}, F1: {m['f1_score']:.4f})")
    else:
        print("2. Precision >= 80% was not achievable across the tested grid.")

    r60_cfg = optimal_configs["best_precision_recall_gte_60"]
    if r60_cfg["achievable"]:
        m = r60_cfg["metrics"]
        print(f"3. Best Precision with Recall >= 60%: Precision {m['precision']:.4f} at Threshold {m['threshold']:.2f} (Rec: {m['recall']:.4f}, F1: {m['f1_score']:.4f})")
    else:
        print("3. Recall >= 60% was not achievable across the tested grid.")

    # Step 9: Diagnostic Visualizations
    print("\n" + "-" * 50)
    print("STEP: GENERATING PUBLICATION-GRADE VISUALIZATIONS")
    print("-" * 50)
    plot_roc_comparison(roc_dict, y_val_arr)
    plot_pr_comparison(pr_dict, y_val_arr)
    plot_metrics_benchmark_bars(df_comparison)
    plot_confusion_matrices(preds_dict, y_val_arr)
    plot_threshold_tuning_champion(df_threshold_grid, champion_name, optimal_configs)
    plot_calibration_curves(proba_dict, y_val_arr)

    # Step 10: SHAP Explainability
    df_shap_imp = generate_shap_explainability(
        champion_name=champion_name,
        champion_model=champion_model,
        X_val=X_val,
        feature_names=ALL_PREDICTORS,
    )

    # Step 11: Serialize Champion Models & Metadata
    print("\n" + "-" * 50)
    print("STEP: SERIALIZING CHAMPION MODELS & METADATA")
    print("-" * 50)
    save_advanced_model(rf_pipeline, "models/random_forest_champion.joblib")
    save_advanced_model(xgb_pipeline, "models/xgboost_champion.joblib")
    save_advanced_model(lgb_pipeline, "models/lightgbm_champion.joblib")
    save_advanced_model(cb_model, "models/catboost_champion.joblib")

    # Serialize complete benchmark metadata
    metadata = {
        "phase": "3.2",
        "benchmark_timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "champion_model": champion_name,
        "champion_metrics": df_comparison.iloc[0].to_dict(),
        "models_benchmarked": df_comparison["model_name"].tolist(),
        "best_hyperparameters": {
            "random_forest": rf_best_params,
            "xgboost": xgb_best_params,
            "lightgbm": lgb_best_params,
            "catboost": cb_best_params,
        },
        "optimal_thresholds_champion": {
            "best_f1": best_f1_cfg,
            "best_recall_precision_gte_80": p80_cfg,
            "best_precision_recall_gte_60": r60_cfg,
        },
        "feature_summary": {
            "total_predictors": len(ALL_PREDICTORS),
            "numerical_features_count": len(NUMERICAL_FEATURES),
            "categorical_features_count": len(CATEGORICAL_FEATURES),
            "excluded_features": EXCLUDED_FEATURES,
        },
        "data_summary": {
            "train_samples": len(X_train),
            "val_samples": len(X_val),
            "test_set_status": "UNTOUCHED - strictly held out for final evaluation",
        },
        "top_shap_features": df_shap_imp.head(10).to_dict(orient="records"),
    }

    meta_path = "models/phase_3_2_benchmark_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, default=str)
    print(f"Saved benchmark metadata to {meta_path}")

    print("\n" + "=" * 80)
    print("PHASE 3.2 ADVANCED MODEL BENCHMARKING COMPLETED SUCCESSFULLY")
    print("=" * 80)


if __name__ == "__main__":
    main()

