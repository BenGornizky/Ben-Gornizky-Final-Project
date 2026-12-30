"""Ex-ante market-regime labelling (bull / bear / sideways).

Regimes are defined from a benchmark's own trailing price action, so the label at day t
uses only data up to t (causal) — you could have known the regime in real time. We then
report each strategy's metrics *within* each regime, which answers the proposal's
"does sentiment help more in some regimes?" question honestly.

Rule: relative to the 200-day MA and its recent slope,
    bull     = price above a rising MA
    bear     = price below a falling MA
    sideways = everything else
"""
from __future__ import annotations

import pandas as pd


def label_regimes(benchmark_close: pd.Series, ma_window: int = 200, slope_window: int = 20) -> pd.Series:
    close = benchmark_close.astype("float64")
    ma = close.rolling(ma_window).mean()
    slope = ma.diff(slope_window)
    above = close > ma

    regime = pd.Series("sideways", index=close.index, dtype="object")
    regime[above & (slope > 0)] = "bull"
    regime[(~above) & (slope < 0)] = "bear"
    regime[ma.isna()] = "unknown"  # warm-up period
    regime.name = "regime"
    return regime


def per_regime(metric_series: pd.Series, regime: pd.Series) -> pd.DataFrame:
    """Aggregate a per-bar quantity (e.g. strategy returns) by regime."""
    df = pd.DataFrame({"value": metric_series, "regime": regime.reindex(metric_series.index)})
    g = df.groupby("regime")["value"]
    return pd.DataFrame({"n": g.size(), "mean": g.mean(), "std": g.std()}).reset_index()
