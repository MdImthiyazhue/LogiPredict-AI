"""Advanced Machine Learning Models for Phase 3.2 Model Benchmarking.

Implements pipelines and tuning routines for:
1. Random Forest (sklearn.ensemble.RandomForestClassifier)
2. XGBoost (xgboost.XGBClassifier)
3. LightGBM (lightgbm.LGBMClassifier)
4. CatBoost (catboost.CatBoostClassifier)

Adheres strictly to the 35 approved KEEP features from Phase 2.7,
leakage-safe preprocessing, out-of-time chronological validation,
and test-set isolation.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from src.models.logistic_regression import (
    ALL_PREDICTORS,
    CATEGORICAL_FEATURES,
    EXCLUDED_FEATURES,
    NUMERICAL_FEATURES,
    TARGET_COLUMN,
)


def _create_study(random_state: int) -> Any:
    """Create a quiet Optuna study.

    Optuna, LightGBM and XGBoost are imported where they are used because the API only needs
    CatBoost to serve predictions.
    """
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    return optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_state))


def build_tree_preprocessor(
    numerical_cols: Optional[List[str]] = None,
    categorical_cols: Optional[List[str]] = None,
) -> ColumnTransformer:
    """Build a leak-safe preprocessing transformer for tree-based models.

    Encodes categorical features into integer representations using OrdinalEncoder
    with unseen level handling (handle_unknown='use_encoded_value', unknown_value=-1).
    Passes numerical features directly through without loss of precision.

    Parameters
    ----------
    numerical_cols : Optional[List[str]], optional
        List of numerical feature names. Defaults to NUMERICAL_FEATURES.
    categorical_cols : Optional[List[str]], optional
        List of categorical feature names. Defaults to CATEGORICAL_FEATURES.

    Returns
    -------
    ColumnTransformer
        Unfitted ColumnTransformer instance preserving 35 features.
    """
    if numerical_cols is None:
        numerical_cols = list(NUMERICAL_FEATURES)
    if categorical_cols is None:
        categorical_cols = list(CATEGORICAL_FEATURES)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numerical_cols),
            (
                "cat",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                categorical_cols,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


class CatBoostModelWrapper(BaseEstimator, ClassifierMixin):
    """Scikit-learn compatible wrapper for CatBoostClassifier with native categorical support.

    Converts categorical features into strings to enable native CatBoost handling
    while providing standard fit, predict, and predict_proba interfaces.
    """

    def __init__(
        self,
        iterations: int = 200,
        depth: int = 6,
        learning_rate: float = 0.08,
        l2_leaf_reg: float = 3.0,
        random_seed: int = 42,
        cat_features: Optional[List[str]] = None,
        verbose: int = 0,
        thread_count: int = -1,
    ) -> None:
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.l2_leaf_reg = l2_leaf_reg
        self.random_seed = random_seed
        self.cat_features = cat_features if cat_features is not None else list(CATEGORICAL_FEATURES)
        self.verbose = verbose
        self.thread_count = thread_count
        self.model_: Optional[CatBoostClassifier] = None

    def _prepare_data(self, X: pd.DataFrame) -> pd.DataFrame:
        """Ensure categorical features are string-typed for CatBoost."""
        X_copy = X.copy()
        for col in self.cat_features:
            if col in X_copy.columns:
                X_copy[col] = X_copy[col].astype(str)
        return X_copy

    def fit(
        self,
        X: pd.DataFrame,
        y: Union[pd.Series, np.ndarray],
    ) -> CatBoostModelWrapper:
        X_prep = self._prepare_data(X)
        y_arr = np.asarray(y).astype(int)

        self.model_ = CatBoostClassifier(
            iterations=self.iterations,
            depth=self.depth,
            learning_rate=self.learning_rate,
            l2_leaf_reg=self.l2_leaf_reg,
            random_seed=self.random_seed,
            cat_features=self.cat_features,
            verbose=self.verbose,
            thread_count=self.thread_count,
        )
        self.model_.fit(X_prep, y_arr)
        self.classes_ = self.model_.classes_
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("Model is not fitted yet.")
        X_prep = self._prepare_data(X)
        return self.model_.predict(X_prep).astype(int)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("Model is not fitted yet.")
        X_prep = self._prepare_data(X)
        return self.model_.predict_proba(X_prep)

    @property
    def feature_importances_(self) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("Model is not fitted yet.")
        return self.model_.get_feature_importance()


def build_random_forest_pipeline(
    n_estimators: int = 150,
    max_depth: Optional[int] = 12,
    min_samples_split: int = 5,
    min_samples_leaf: int = 2,
    max_features: Union[str, float] = "sqrt",
    random_state: int = 42,
    n_jobs: int = -1,
) -> Pipeline:
    """Build a complete Random Forest Pipeline with tree preprocessor."""
    preprocessor = build_tree_preprocessor()
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", clf)])


def build_xgboost_pipeline(
    n_estimators: int = 150,
    max_depth: int = 5,
    learning_rate: float = 0.08,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    min_child_weight: int = 3,
    random_state: int = 42,
    n_jobs: int = -1,
) -> Pipeline:
    """Build a complete XGBoost Pipeline with tree preprocessor."""
    preprocessor = build_tree_preprocessor()
    from xgboost import XGBClassifier

    clf = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        min_child_weight=min_child_weight,
        tree_method="hist",
        random_state=random_state,
        n_jobs=n_jobs,
        eval_metric="logloss",
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", clf)])


def build_lightgbm_pipeline(
    n_estimators: int = 150,
    max_depth: int = 6,
    num_leaves: int = 31,
    learning_rate: float = 0.08,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    min_child_samples: int = 20,
    random_state: int = 42,
    n_jobs: int = -1,
) -> Pipeline:
    """Build a complete LightGBM Pipeline with tree preprocessor."""
    preprocessor = build_tree_preprocessor()
    from lightgbm import LGBMClassifier

    clf = LGBMClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        num_leaves=num_leaves,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        min_child_samples=min_child_samples,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=-1,
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", clf)])


def build_catboost_model(
    iterations: int = 200,
    depth: int = 6,
    learning_rate: float = 0.08,
    l2_leaf_reg: float = 3.0,
    random_seed: int = 42,
    thread_count: int = -1,
) -> CatBoostModelWrapper:
    """Build a CatBoost wrapper configured for native categorical handling."""
    return CatBoostModelWrapper(
        iterations=iterations,
        depth=depth,
        learning_rate=learning_rate,
        l2_leaf_reg=l2_leaf_reg,
        random_seed=random_seed,
        thread_count=thread_count,
    )


def tune_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    n_trials: int = 10,
    random_state: int = 42,
) -> Tuple[Dict[str, Any], Pipeline]:
    """Tune Random Forest hyperparameters using Optuna maximizing Validation ROC-AUC."""
    y_val_arr = np.asarray(y_val).astype(int)

    def objective(trial: Any) -> float:
        n_estimators = trial.suggest_categorical("n_estimators", [100, 150, 200])
        max_depth = trial.suggest_int("max_depth", 6, 14)
        min_samples_split = trial.suggest_int("min_samples_split", 2, 10)
        min_samples_leaf = trial.suggest_int("min_samples_leaf", 1, 5)

        pipe = build_random_forest_pipeline(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
        )
        pipe.fit(X_train, y_train)
        preds_proba = pipe.predict_proba(X_val)[:, 1]
        return float(roc_auc_score(y_val_arr, preds_proba))

    study = _create_study(random_state)
    study.optimize(objective, n_trials=n_trials)

    best_params = study.best_params
    best_pipe = build_random_forest_pipeline(
        n_estimators=best_params["n_estimators"],
        max_depth=best_params["max_depth"],
        min_samples_split=best_params["min_samples_split"],
        min_samples_leaf=best_params["min_samples_leaf"],
        random_state=random_state,
    )
    best_pipe.fit(X_train, y_train)
    return best_params, best_pipe


def tune_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    n_trials: int = 12,
    random_state: int = 42,
) -> Tuple[Dict[str, Any], Pipeline]:
    """Tune XGBoost hyperparameters using Optuna maximizing Validation ROC-AUC."""
    y_val_arr = np.asarray(y_val).astype(int)

    def objective(trial: Any) -> float:
        n_estimators = trial.suggest_categorical("n_estimators", [100, 150, 200])
        max_depth = trial.suggest_int("max_depth", 4, 8)
        learning_rate = trial.suggest_float("learning_rate", 0.03, 0.15, log=True)
        subsample = trial.suggest_float("subsample", 0.7, 0.95)
        colsample_bytree = trial.suggest_float("colsample_bytree", 0.7, 0.95)

        pipe = build_xgboost_pipeline(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            random_state=random_state,
        )
        pipe.fit(X_train, y_train)
        preds_proba = pipe.predict_proba(X_val)[:, 1]
        return float(roc_auc_score(y_val_arr, preds_proba))

    study = _create_study(random_state)
    study.optimize(objective, n_trials=n_trials)

    best_params = study.best_params
    best_pipe = build_xgboost_pipeline(
        n_estimators=best_params["n_estimators"],
        max_depth=best_params["max_depth"],
        learning_rate=best_params["learning_rate"],
        subsample=best_params["subsample"],
        colsample_bytree=best_params["colsample_bytree"],
        random_state=random_state,
    )
    best_pipe.fit(X_train, y_train)
    return best_params, best_pipe


def tune_lightgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    n_trials: int = 12,
    random_state: int = 42,
) -> Tuple[Dict[str, Any], Pipeline]:
    """Tune LightGBM hyperparameters using Optuna maximizing Validation ROC-AUC."""
    y_val_arr = np.asarray(y_val).astype(int)

    def objective(trial: Any) -> float:
        n_estimators = trial.suggest_categorical("n_estimators", [100, 150, 200])
        max_depth = trial.suggest_int("max_depth", 4, 8)
        num_leaves = trial.suggest_int("num_leaves", 15, 63)
        learning_rate = trial.suggest_float("learning_rate", 0.03, 0.15, log=True)
        subsample = trial.suggest_float("subsample", 0.7, 0.95)
        colsample_bytree = trial.suggest_float("colsample_bytree", 0.7, 0.95)

        pipe = build_lightgbm_pipeline(
            n_estimators=n_estimators,
            max_depth=max_depth,
            num_leaves=num_leaves,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            random_state=random_state,
        )
        pipe.fit(X_train, y_train)
        preds_proba = pipe.predict_proba(X_val)[:, 1]
        return float(roc_auc_score(y_val_arr, preds_proba))

    study = _create_study(random_state)
    study.optimize(objective, n_trials=n_trials)

    best_params = study.best_params
    best_pipe = build_lightgbm_pipeline(
        n_estimators=best_params["n_estimators"],
        max_depth=best_params["max_depth"],
        num_leaves=best_params["num_leaves"],
        learning_rate=best_params["learning_rate"],
        subsample=best_params["subsample"],
        colsample_bytree=best_params["colsample_bytree"],
        random_state=random_state,
    )
    best_pipe.fit(X_train, y_train)
    return best_params, best_pipe


def tune_catboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    n_trials: int = 10,
    random_state: int = 42,
) -> Tuple[Dict[str, Any], CatBoostModelWrapper]:
    """Tune CatBoost hyperparameters using Optuna maximizing Validation ROC-AUC."""
    y_val_arr = np.asarray(y_val).astype(int)

    def objective(trial: Any) -> float:
        iterations = trial.suggest_categorical("iterations", [100, 150, 200])
        depth = trial.suggest_int("depth", 4, 8)
        learning_rate = trial.suggest_float("learning_rate", 0.03, 0.15, log=True)
        l2_leaf_reg = trial.suggest_float("l2_leaf_reg", 1.0, 10.0)

        model = build_catboost_model(
            iterations=iterations,
            depth=depth,
            learning_rate=learning_rate,
            l2_leaf_reg=l2_leaf_reg,
            random_seed=random_state,
        )
        model.fit(X_train, y_train)
        preds_proba = model.predict_proba(X_val)[:, 1]
        return float(roc_auc_score(y_val_arr, preds_proba))

    study = _create_study(random_state)
    study.optimize(objective, n_trials=n_trials)

    best_params = study.best_params
    best_model = build_catboost_model(
        iterations=best_params["iterations"],
        depth=best_params["depth"],
        learning_rate=best_params["learning_rate"],
        l2_leaf_reg=best_params["l2_leaf_reg"],
        random_seed=random_state,
    )
    best_model.fit(X_train, y_train)
    return best_params, best_model


def get_feature_importances(
    model: Union[Pipeline, CatBoostModelWrapper],
    feature_names: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Extract and sort feature importances from a tree-based model or pipeline.

    Parameters
    ----------
    model : Pipeline or CatBoostModelWrapper
        Fitted model.
    feature_names : Optional[List[str]], optional
        Names of the features. Defaults to ALL_PREDICTORS (35 features).

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ['feature', 'importance'] sorted descending.
    """
    if feature_names is None:
        feature_names = list(NUMERICAL_FEATURES + CATEGORICAL_FEATURES)

    if isinstance(model, Pipeline):
        classifier = model.named_steps["classifier"]
        importances = classifier.feature_importances_
    elif isinstance(model, CatBoostModelWrapper):
        importances = model.feature_importances_
    else:
        importances = getattr(model, "feature_importances_", None)
        if importances is None:
            raise ValueError(f"Cannot extract feature_importances_ from {type(model)}")

    df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances,
    }).sort_values(by="importance", ascending=False).reset_index(drop=True)

    # Normalize to percentages
    total_imp = df["importance"].sum()
    if total_imp > 0:
        df["importance_pct"] = (df["importance"] / total_imp) * 100
    else:
        df["importance_pct"] = 0.0

    return df


def save_advanced_model(
    model: Any,
    filepath: Union[str, Path],
    metadata: Optional[Dict[str, Any]] = None,
    metadata_filepath: Optional[Union[str, Path]] = None,
) -> None:
    """Serialize an advanced model and its metadata."""
    model_path = Path(filepath)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    if metadata is not None:
        if metadata_filepath is None:
            meta_path = model_path.with_suffix(".json")
        else:
            meta_path = Path(metadata_filepath)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, default=str)


def load_advanced_model(filepath: Union[str, Path]) -> Any:
    """Load a serialized model from disk."""
    model_path = Path(filepath)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found at {model_path}")
    return joblib.load(model_path)

