"""P2 tests: labels are correct, causal in their threshold, and forward-truncated."""
from __future__ import annotations

import numpy as np
import pandas as pd

from hybrid.config import LabelingConfig
from hybrid.labeling.labels import (
    directional_label,
    forward_return,
    make_labels,
    neutral_band,
)


def test_forward_return_math():
    close = pd.Series([100.0, 110.0, 121.0, 133.1])
    fwd1 = forward_return(close, 1)
    assert np.isclose(fwd1.iloc[0], 0.10)
    assert np.isclose(fwd1.iloc[1], 0.10)
    assert np.isnan(fwd1.iloc[-1])  # no future for the last row


def test_directional_label_signs():
    fwd = pd.Series([0.05, -0.05, 0.0, np.nan])
    theta = pd.Series([0.02, 0.02, 0.02, 0.02])
    lab = directional_label(fwd, theta)
    assert list(lab.iloc[:3]) == [1.0, -1.0, 0.0]
    assert np.isnan(lab.iloc[3])


def test_vol_scaled_band_is_causal_and_positive():
    close = pd.Series(100 + np.cumsum(np.random.default_rng(1).normal(0, 1, 200)))
    cfg = LabelingConfig(vol_window=20, neutral_band_k=0.5, horizon_short=5, horizon_medium=21)
    theta = neutral_band(close, 5, cfg)
    # first (vol_window) values undefined (needs trailing window) -> causal
    assert theta.iloc[:20].isna().all()
    assert (theta.dropna() >= 0).all()


def test_make_labels_tail_is_nan():
    close = pd.Series(100 + np.cumsum(np.random.default_rng(2).normal(0, 1, 300)))
    cfg = LabelingConfig(horizon_short=5, horizon_medium=21)
    lab = make_labels(close, cfg)
    assert lab["label_medium"].tail(21).isna().all()
    assert lab["label_short"].tail(5).isna().all()
    # columns use the non-colliding 'fwd_' prefix
    assert {"fwd_short", "fwd_medium", "label_short", "label_medium"}.issubset(lab.columns)
