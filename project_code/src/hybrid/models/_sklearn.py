"""Adapter wrapping any sklearn-style classifier as a BaseDirectionalModel.

Handles two things uniformly for every model:
1. label mapping {-1, 0, +1} <-> internal {0, 1, 2} (== column index in CLASS_ORDER),
2. re-inflating predict_proba to a full (n, 3) matrix even when a training fold happens
   to contain only 2 of the 3 classes (common in calm periods).

A fold-local preprocessor (median-impute + standardise) is fit on train only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..features.scaling import make_preprocessor
from .base import BaseDirectionalModel

# {-1,0,1} -> {0,1,2}; the internal code equals the column index in CLASS_ORDER.
_TO_INTERNAL = {-1.0: 0, 0.0: 1, 1.0: 2}


class WrappedClassifier(BaseDirectionalModel):
    def __init__(self, estimator):
        self.estimator = estimator
        self.pre = make_preprocessor()

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "WrappedClassifier":
        # preprocessor emits a named DataFrame; passing named frames to fit AND predict
        # keeps sklearn's feature-name check consistent (no spurious warnings).
        Xs = self.pre.fit_transform(X)
        y_int = y.astype(float).map(_TO_INTERNAL).astype(int)
        self.estimator.fit(Xs, y_int)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        Xs = self.pre.transform(X)
        raw = self.estimator.predict_proba(Xs)
        out = np.zeros((Xs.shape[0], 3), dtype="float64")
        for j, c in enumerate(self.estimator.classes_):
            out[:, int(c)] = raw[:, j]
        return out
