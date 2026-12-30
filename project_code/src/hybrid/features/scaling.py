"""Fold-aware preprocessing.

The one rule that matters: **fit on the training fold only, transform everything.**
Returning an sklearn ``Pipeline`` (median-impute -> standard-scale) lets the
walk-forward loop call ``fit`` on the train slice and ``transform`` on the test
slice, so no test-fold statistic ever leaks into training. See tests/test_scaling.py.
"""
from __future__ import annotations

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_preprocessor() -> Pipeline:
    """Median imputation (robust to fat-tailed financial features) + standardisation.

    Emits a pandas DataFrame (``set_output``) so feature names flow through to the
    model — keeps LightGBM/sklearn feature-name checks consistent and gives real
    names in feature-importance reports.
    """
    pipe = Pipeline(
        steps=[
            # keep_empty_features: a column that is all-NaN in a given train fold (e.g.
            # Fear & Greed in pre-2021 folds) is kept and filled with 0, then zeroed by
            # the scaler — so the feature set stays stable across folds (no dropped
            # columns, no noisy warnings) and the signal simply contributes nothing there.
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]
    )
    pipe.set_output(transform="pandas")
    return pipe
