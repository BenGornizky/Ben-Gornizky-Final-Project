"""Random Forest — the secondary/robustness ML model.

Low-variance, few knobs, hard to overfit catastrophically; a good sanity check that
the GBM's edge (if any) is real and not a boosting artefact.
"""
from __future__ import annotations

from .base import BaseDirectionalModel
from ._sklearn import WrappedClassifier

_DEFAULTS = dict(
    n_estimators=400,
    max_depth=None,
    min_samples_leaf=5,
    max_features="sqrt",
    class_weight="balanced_subsample",
    n_jobs=-1,
)


def make_rf(seed: int = 42, **overrides) -> BaseDirectionalModel:
    from sklearn.ensemble import RandomForestClassifier

    params = {**_DEFAULTS, "random_state": seed, **overrides}
    return WrappedClassifier(RandomForestClassifier(**params))
