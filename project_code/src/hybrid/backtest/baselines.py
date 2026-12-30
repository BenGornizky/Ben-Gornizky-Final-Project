"""Signal builders + honest baselines.

A trading result means nothing without something to beat. We always compare against:
* **buy_and_hold** — the "did all this ML actually help?" bar,
* **persistence** — trade yesterday's direction (cheap momentum),
* **random** — random long/flat with matched trade frequency (multiple-comparison sanity),
alongside the model-driven signal (**from_proba** / **from_labels**).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def buy_and_hold(index: pd.Index) -> pd.Series:
    return pd.Series(1.0, index=index)


def from_proba(prob_up: pd.Series, threshold: float = 0.5) -> pd.Series:
    """Long when P(up) exceeds a threshold, else flat."""
    return (prob_up > threshold).astype("float64")


def from_labels(pred: pd.Series) -> pd.Series:
    """Long when the predicted class is 'up' (+1), else flat."""
    return (pred == 1).astype("float64")


def persistence(close: pd.Series) -> pd.Series:
    """Go long if the most recent (lagged) daily return was positive."""
    return (close.pct_change().shift(1) > 0).astype("float64")


def random_signal(index: pd.Index, p_long: float = 0.5, seed: int = 0) -> pd.Series:
    """Random long/flat, ~p_long fraction long. Matched-frequency null strategy."""
    rng = np.random.default_rng(seed)
    return pd.Series((rng.random(len(index)) < p_long).astype("float64"), index=index)
