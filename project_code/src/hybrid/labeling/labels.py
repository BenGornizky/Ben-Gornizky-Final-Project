"""Prediction targets: directional (up/down/neutral) + continuous forward return.

The neutral band ``theta`` is **volatility-scaled and causal**:
``theta_t = k * sigma_daily(t) * sqrt(h)``, where ``sigma_daily`` is the trailing
rolling std of daily returns. Using a causal threshold (past info only) keeps the
labelling defensible; the *direction* is then decided by comparing the realised
h-day forward return against +/- theta. A volatility-scaled band keeps class balance
sane across calm and turbulent periods, unlike a flat +/-1% band.

The forward return legitimately looks into the future — that is what a *label* is.
The last ``h`` rows have no future and are therefore NaN (dropped at train time,
never imputed).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import LabelingConfig


def forward_return(close: pd.Series, h: int) -> pd.Series:
    """h-day forward return: close_{t+h}/close_t - 1."""
    return close.shift(-h) / close - 1.0


def neutral_band(close: pd.Series, h: int, cfg: LabelingConfig) -> pd.Series:
    """Per-day threshold theta_t (causal)."""
    if cfg.band_method == "fixed":
        return pd.Series(cfg.fixed_band, index=close.index, dtype="float64")
    daily = close.pct_change()
    sigma_h = daily.rolling(cfg.vol_window).std() * np.sqrt(h)
    return cfg.neutral_band_k * sigma_h


def directional_label(fwd: pd.Series, theta: pd.Series) -> pd.Series:
    """+1 if fwd > theta, -1 if fwd < -theta, else 0. NaN where fwd/theta undefined."""
    lab = pd.Series(0.0, index=fwd.index, dtype="float64")
    lab[fwd > theta] = 1.0
    lab[fwd < -theta] = -1.0
    lab[fwd.isna() | theta.isna()] = np.nan
    return lab


def make_labels(close: pd.Series, cfg: LabelingConfig) -> pd.DataFrame:
    """Return ret_/theta_/label_ columns for each horizon (short, medium)."""
    out: dict[str, pd.Series] = {}
    for name, h in cfg.horizons.items():
        fwd = forward_return(close, h)
        theta = neutral_band(close, h, cfg)
        # 'fwd_' (not 'ret_') so target columns never collide with return-based
        # feature names like ret_1 / ret_mean_5 in feature_columns() selection.
        out[f"fwd_{name}"] = fwd
        out[f"theta_{name}"] = theta
        out[f"label_{name}"] = directional_label(fwd, theta)
    df = pd.DataFrame(out, index=close.index)
    df.index.name = "date"
    return df


def class_distribution(labels: pd.Series) -> dict[float, float]:
    """Fraction in each of {-1, 0, +1}; examiners always ask about class balance."""
    vc = labels.dropna().value_counts(normalize=True)
    return {c: float(vc.get(c, 0.0)) for c in (-1.0, 0.0, 1.0)}
