"""Logistic Regression pipeline and training utilities for shipment risk prediction.

Includes:
- Feature definitions (25 numerical, 10 categorical, 9 excluded)
- Scikit-learn Pipeline with ColumnTransformer (StandardScaler + OneHotEncoder)
- Hyperparameter tuning, fitting, coefficient analysis, and threshold inference
- Artifact serialization and deserialization
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Authoritative feature definitions from Phase 2.7 integrity audit
NUMERICAL_FEATURES: List[str] = [
    "items_in_order",
    "total_quantity",
    "order_total_value",
    "gross_order_value",
    "total_discount",
    "average_item_price",
    "average_discount_rate",
    "unique_categories",
    "unique_departments",
    "unique_products",
    "days_for_shipment_scheduled",
    "latitude",
    "longitude",
    "order_month",
    "order_quarter",
    "order_day",
    "order_dayofweek",
    "order_hour",
    "is_weekend",
    "is_expedited_shipping",
    "is_multi_item_order",
    "average_quantity_per_item",
    "effective_discount_ratio",
    "is_domestic_destination",
    "is_same_state",
]

CATEGORICAL_FEATURES: List[str] = [
    "shipping_mode",
    "customer_segment",
    "customer_country",
    "customer_state",
    "customer_city",
    "market",
    "order_region",
    "order_country",
    "type",
    "order_time_of_day",
]

EXCLUDED_FEATURES: List[str] = [
    "order_id",
    "late_delivery_risk",
    "order_date",
    "total_order_profit",
    "order_year",
    "order_profit_margin",
    "order_state",
    "order_city",
    "customer_zipcode",
]

ALL_PREDICTORS: List[str] = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN: str = "late_delivery_risk"


def build_preprocessor(
    numerical_cols: Optional[List[str]] = None,
    categorical_cols: Optional[List[str]] = None,
) -> ColumnTransformer:
    """Build a ColumnTransformer preprocessor for numerical and categorical features.

    Numerical features are standardized using StandardScaler.
    Categorical features are one-hot encoded using OneHotEncoder with handle_unknown='ignore'.

    Parameters
    ----------
    numerical_cols : Optional[List[str]], optional
        List of numerical feature names. Defaults to NUMERICAL_FEATURES.
    categorical_cols : Optional[List[str]], optional
        List of categorical feature names. Defaults to CATEGORICAL_FEATURES.

    Returns
    -------
    ColumnTransformer
        Unfitted ColumnTransformer instance.
    """
    if numerical_cols is None:
        numerical_cols = list(NUMERICAL_FEATURES)
    if categorical_cols is None:
        categorical_cols = list(CATEGORICAL_FEATURES)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_cols),
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                categorical_cols,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    return preprocessor


def build_logistic_regression_pipeline(
    C: float = 0.1,
    class_weight: Optional[Union[str, Dict[int, float]]] = None,
    penalty: str = "l2",
    solver: str = "lbfgs",
    max_iter: int = 1000,
    random_state: int = 42,
    numerical_cols: Optional[List[str]] = None,
    categorical_cols: Optional[List[str]] = None,
) -> Pipeline:
    """Construct an end-to-end scikit-learn Pipeline with preprocessor and LogisticRegression.

    Parameters
    ----------
    C : float, default=0.1
        Inverse regularization strength.
    class_weight : Optional[Union[str, Dict[int, float]]], default=None
        Weights associated with classes. None or 'balanced'.
    penalty : str, default='l2'
        Regularization norm.
    solver : str, default='lbfgs'
        Optimization algorithm.
    max_iter : int, default=1000
        Maximum iterations for solver convergence.
    random_state : int, default=42
        Seed for reproducibility.
    numerical_cols : Optional[List[str]], optional
        Numerical columns to include.
    categorical_cols : Optional[List[str]], optional
        Categorical columns to include.

    Returns
    -------
    Pipeline
        Unfitted Pipeline containing 'preprocessor' and 'classifier'.
    """
    preprocessor = build_preprocessor(
        numerical_cols=numerical_cols,
        categorical_cols=categorical_cols,
    )

    classifier = LogisticRegression(
        C=C,
        class_weight=class_weight,
        penalty=penalty,
        solver=solver,
        max_iter=max_iter,
        random_state=random_state,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )
    return pipeline


def train_logistic_regression(
    X_train: pd.DataFrame,
    y_train: Union[pd.Series, np.ndarray],
    C: float = 0.1,
    class_weight: Optional[Union[str, Dict[int, float]]] = None,
    max_iter: int = 1000,
    random_state: int = 42,
    numerical_cols: Optional[List[str]] = None,
    categorical_cols: Optional[List[str]] = None,
) -> Pipeline:
    """Fit a Logistic Regression pipeline exclusively on training data.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training feature set.
    y_train : Union[pd.Series, np.ndarray]
        Training target labels.
    C : float, default=0.1
        Inverse regularization strength.
    class_weight : Optional[Union[str, Dict[int, float]]], default=None
        Class weight setting.
    max_iter : int, default=1000
        Maximum solver iterations.
    random_state : int, default=42
        Reproducibility seed.
    numerical_cols : Optional[List[str]], optional
        Numerical feature subset.
    categorical_cols : Optional[List[str]], optional
        Categorical feature subset.

    Returns
    -------
    Pipeline
        Fitted scikit-learn Pipeline.
    """
    pipeline = build_logistic_regression_pipeline(
        C=C,
        class_weight=class_weight,
        max_iter=max_iter,
        random_state=random_state,
        numerical_cols=numerical_cols,
        categorical_cols=categorical_cols,
    )
    y_arr = np.asarray(y_train).astype(int)
    pipeline.fit(X_train, y_arr)
    return pipeline


def tune_logistic_regression(
    X_train: pd.DataFrame,
    y_train: Union[pd.Series, np.ndarray],
    X_val: pd.DataFrame,
    y_val: Union[pd.Series, np.ndarray],
    c_values: Optional[List[float]] = None,
    class_weights: Optional[List[Optional[str]]] = None,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Tune Logistic Regression hyperparameters across C values and class_weight options.

    Evaluates models on validation data using ROC-AUC, PR-AUC, F1-score, and Accuracy.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training features.
    y_train : Union[pd.Series, np.ndarray]
        Training target.
    X_val : pd.DataFrame
        Validation features.
    y_val : Union[pd.Series, np.ndarray]
        Validation target.
    c_values : Optional[List[float]], optional
        C grid values to explore. Default [0.001, 0.01, 0.1, 1.0, 10.0].
    class_weights : Optional[List[Optional[str]]], optional
        Class weight settings. Default [None, 'balanced'].
    random_state : int, default=42
        Reproducibility seed.

    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, Any]]
        (DataFrame of tuning results, dictionary of best parameter configuration).
    """
    from src.evaluation.metrics import calculate_classification_metrics

    if c_values is None:
        c_values = [0.001, 0.01, 0.1, 1.0, 10.0]
    if class_weights is None:
        class_weights = [None, "balanced"]

    y_val_arr = np.asarray(y_val).astype(int)
    results: List[Dict[str, Any]] = []

    best_config: Optional[Dict[str, Any]] = None
    best_roc_auc: float = -1.0

    for cw in class_weights:
        for c in c_values:
            pipe = train_logistic_regression(
                X_train=X_train,
                y_train=y_train,
                C=c,
                class_weight=cw,
                random_state=random_state,
            )
            y_pred = pipe.predict(X_val)
            y_proba = pipe.predict_proba(X_val)[:, 1]

            m = calculate_classification_metrics(
                y_true=y_val_arr,
                y_pred=y_pred,
                y_proba=y_proba,
                threshold=0.5,
            )

            row = {
                "C": c,
                "class_weight": str(cw),
                "val_accuracy": m["accuracy"],
                "val_balanced_accuracy": m["balanced_accuracy"],
                "val_precision": m["precision"],
                "val_recall": m["recall"],
                "val_f1": m["f1"],
                "val_roc_auc": m["roc_auc"],
                "val_pr_auc": m["pr_auc"],
            }
            results.append(row)

            # Track optimal model by validation ROC-AUC, then F1-score
            if m["roc_auc"] > best_roc_auc:
                best_roc_auc = m["roc_auc"]
                best_config = {
                    "C": c,
                    "class_weight": cw,
                    "val_roc_auc": m["roc_auc"],
                    "val_pr_auc": m["pr_auc"],
                    "val_f1": m["f1"],
                    "val_accuracy": m["accuracy"],
                }

    df_results = pd.DataFrame(results)
    return df_results, best_config or {}


def get_model_coefficients(pipeline: Pipeline) -> pd.DataFrame:
    """Extract and rank feature coefficients from a fitted LogisticRegression pipeline.

    Parameters
    ----------
    pipeline : Pipeline
        Fitted scikit-learn Pipeline with 'preprocessor' and 'classifier'.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ['feature', 'coefficient', 'abs_coefficient', 'direction']
        sorted descending by absolute coefficient magnitude.
    """
    classifier: LogisticRegression = pipeline.named_steps["classifier"]
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]

    feature_names = preprocessor.get_feature_names_out()
    coefficients = classifier.coef_[0]

    # Clean up prefixes from ColumnTransformer for readability
    clean_names = []
    for name in feature_names:
        if name.startswith("num__"):
            clean_names.append(name.replace("num__", ""))
        elif name.startswith("cat__"):
            clean_names.append(name.replace("cat__", ""))
        else:
            clean_names.append(name)

    df_coefs = pd.DataFrame({
        "feature": clean_names,
        "coefficient": coefficients,
        "abs_coefficient": np.abs(coefficients),
        "direction": np.where(coefficients >= 0, "Increases Risk", "Decreases Risk"),
    })

    df_coefs = df_coefs.sort_values(by="abs_coefficient", ascending=False).reset_index(drop=True)
    return df_coefs


def predict_with_threshold(
    pipeline: Pipeline,
    X: pd.DataFrame,
    threshold: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate binary predictions and probability estimates given a custom threshold.

    Parameters
    ----------
    pipeline : Pipeline
        Fitted pipeline.
    X : pd.DataFrame
        Input features.
    threshold : float, default=0.5
        Decision threshold for positive class (late_delivery_risk = 1).

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (binary_predictions, positive_class_probabilities)
    """
    probabilities = pipeline.predict_proba(X)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    return predictions, probabilities


def save_model(
    pipeline: Pipeline,
    filepath: Union[str, Path],
    metadata: Optional[Dict[str, Any]] = None,
    metadata_filepath: Optional[Union[str, Path]] = None,
) -> None:
    """Serialize a fitted pipeline and its metadata to disk.

    Parameters
    ----------
    pipeline : Pipeline
        Fitted pipeline to save.
    filepath : Union[str, Path]
        Path to save the .joblib file.
    metadata : Optional[Dict[str, Any]], optional
        Metadata dictionary to serialize to JSON alongside the model.
    metadata_filepath : Optional[Union[str, Path]], optional
        Custom path for metadata JSON. If None, derived from filepath by replacing extension.
    """
    model_path = Path(filepath)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(pipeline, model_path)

    if metadata is not None:
        if metadata_filepath is None:
            meta_path = model_path.with_suffix(".json")
        else:
            meta_path = Path(metadata_filepath)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, default=str)


def load_model(filepath: Union[str, Path]) -> Pipeline:
    """Load a serialized scikit-learn Pipeline from disk.

    Parameters
    ----------
    filepath : Union[str, Path]
        Path to .joblib model file.

    Returns
    -------
    Pipeline
        Loaded scikit-learn Pipeline.
    """
    model_path = Path(filepath)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found at {model_path}")
    return joblib.load(model_path)

