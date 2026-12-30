"""Combine an ML probability with a GP boolean rule into one trading position.

Three modes (config-selectable), from most interpretable to most flexible:

* **filter** (default, most interpretable): take the ML long only when the GP rule
  *also* says long -> position = (P_up > thr) AND rule. The GP acts as a readable risk
  gate you can recite to the committee ("go long when the model is bullish AND
  RSI is above normal AND the VIX is calm").
* **ensemble**: convex blend of the ML probability and the GP signal, thresholded.
* **feature** (stacking): NOT IMPLEMENTED. Intended: feed the GP signal to the ML model
  as an extra input at fit time. The runner does not do this, so this mode raises.

Reported alongside ML-only and GP-only so the hybrid's contribution is falsifiable.
"""
from __future__ import annotations

import pandas as pd

from ..config import HybridConfig


def combine(
    prob_up: pd.Series, gp_signal: pd.Series, cfg: HybridConfig, threshold: float = 0.5
) -> pd.Series:
    """Return a long/flat position series from an ML P(up) and a GP boolean signal."""
    idx = prob_up.index
    gp_long = (gp_signal.reindex(idx).fillna(0.0) > 0).astype("float64")
    ml_long = (prob_up > threshold).astype("float64")

    if cfg.mode == "filter":
        return (ml_long.astype(bool) & gp_long.astype(bool)).astype("float64")
    if cfg.mode == "ensemble":
        w = cfg.ensemble_weight
        score = w * prob_up + (1.0 - w) * gp_long
        return (score > threshold).astype("float64")
    if cfg.mode == "feature":
        # Previously returned ml_long silently, which made "stacking" identical to ML-only.
        raise NotImplementedError("hybrid mode 'feature' (stacking) is not implemented")
    raise ValueError(f"unknown hybrid mode {cfg.mode!r}")
