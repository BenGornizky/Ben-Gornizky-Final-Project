"""Gradient-boosted trees (LightGBM) — the primary ML model.

Fast on CPU, strong on tabular financial features, handles mixed-scale inputs. Tuned
conservatively (shallow-ish, regularised) because financial signal is weak and noisy —
an over-eager booster memorises noise.
"""
from __future__ import annotations

from .base import BaseDirectionalModel
from ._sklearn import WrappedClassifier

_DEFAULTS = dict(
    n_estimators=300,
    learning_rate=0.03,
    num_leaves=31,
    max_depth=-1,
    min_child_samples=30,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    class_weight="balanced",
    n_jobs=-1,
    verbose=-1,
)


def make_gbm(seed: int = 42, **overrides) -> BaseDirectionalModel:
    from lightgbm import LGBMClassifier

    params = {**_DEFAULTS, "random_state": seed, **overrides}
    return WrappedClassifier(LGBMClassifier(**params))
