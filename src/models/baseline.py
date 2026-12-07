"""Dummy Baseline Classifier for shipment risk prediction.

Implements a non-learning baseline using heuristic/frequency strategies
to serve as the minimum performance threshold for all trained ML models.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier


class DummyBaselineClassifier(BaseEstimator, ClassifierMixin):
    """Baseline classification model wrapping sklearn's DummyClassifier.

    Serves as the empirical lower-bound benchmark for classification performance.
    By default, uses the 'most_frequent' strategy, predicting the dominant
    training class (majority class) for all observations.

    Parameters
    ----------
    strategy : str, default='most_frequent'
        Strategy to use for predictions:
        - 'most_frequent': Always predicts the most frequent class label in y.
        - 'prior': Predicts class proportional to class frequencies.
        - 'uniform': Generates predictions uniformly at random.
        - 'constant': Always predicts a constant label.
    constant : int, optional
        Constant integer label to predict if strategy='constant'.
    random_state : int, default=42
        Seed for reproducibility when using random strategies.
    """

    def __init__(
        self,
        strategy: str = "most_frequent",
        constant: Optional[int] = None,
        random_state: int = 42,
    ) -> None:
        self.strategy = strategy
        self.constant = constant
        self.random_state = random_state
        self.classifier_ = DummyClassifier(
            strategy=self.strategy,
            constant=self.constant,
            random_state=self.random_state,
        )
        self.is_fitted_ = False
        self.classes_: Optional[np.ndarray] = None
        self.dominant_class_: Optional[int] = None

    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        y: Union[pd.Series, np.ndarray],
    ) -> DummyBaselineClassifier:
        """Fit the dummy baseline classifier against the training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training feature set (ignored by DummyClassifier).
        y : array-like of shape (n_samples,)
            Target class labels.

        Returns
        -------
        DummyBaselineClassifier
            Fitted classifier instance.
        """
        y_arr = np.asarray(y).astype(int)
        self.classifier_.fit(X, y_arr)
        self.classes_ = self.classifier_.classes_
        self.dominant_class_ = int(self.classifier_.n_classes_)  # or most frequent
        self.is_fitted_ = True
        return self

    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Generate predictions using the baseline strategy.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Features to predict on.

        Returns
        -------
        np.ndarray
            Predicted class labels.
        """
        if not self.is_fitted_:
            raise RuntimeError("Model has not been fitted yet. Call fit() first.")
        return self.classifier_.predict(X)

    def predict_proba(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Return class probability estimates.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Features to predict on.

        Returns
        -------
        np.ndarray of shape (n_samples, n_classes)
            Predicted probabilities for each class.
        """
        if not self.is_fitted_:
            raise RuntimeError("Model has not been fitted yet. Call fit() first.")
        return self.classifier_.predict_proba(X)

