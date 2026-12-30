"""Common interface for the predictive models (classical + deep).

The directional task is 3-class: down (-1), neutral (0), up (+1). Every model
exposes ``fit`` / ``predict_proba`` / ``predict`` and reports ``classes_`` in a
fixed order so downstream code (backtest, hybrid combiner) never has to guess
which column is "up".
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

#: Canonical class order used everywhere. Index 2 == "up".
CLASS_ORDER = (-1, 0, 1)
UP_INDEX = CLASS_ORDER.index(1)
DOWN_INDEX = CLASS_ORDER.index(-1)


class BaseDirectionalModel(ABC):
    """Abstract 3-class directional classifier."""

    classes_ = np.array(CLASS_ORDER)

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "BaseDirectionalModel":
        """Fit on a single (train) fold. Must not peek at anything outside X/y."""

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return an (n, 3) array of class probabilities in :data:`CLASS_ORDER`."""

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Hard label = argmax probability, mapped back to {-1, 0, 1}."""
        proba = self.predict_proba(X)
        idx = np.asarray(proba).argmax(axis=1)
        return self.classes_[idx]

    def prob_up(self, X: pd.DataFrame) -> np.ndarray:
        """Convenience: P(up) column, the signal the backtest consumes."""
        return np.asarray(self.predict_proba(X))[:, UP_INDEX]
