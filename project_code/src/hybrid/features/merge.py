"""Assemble the per-ticker modelling table: technical + sentiment + lags/rolling + labels.

Leakage discipline enforced here:
* Sentiment is aligned onto the ticker's trading days with **forward-fill only**
  (a value is carried forward, never backward — see data/calendar.align_daily).
* Lagged features are ``shift(k)`` copies (value from k days ago), i.e. strictly past.
* Rolling stats use trailing windows.
Therefore every predictor column at day t depends only on data up to day t; the
labels (forward returns) are the only columns that look ahead, by design.
"""
from __future__ import annotations

import pandas as pd

from ..config import FeaturesConfig, LabelingConfig
from ..data.calendar import align_daily
from ..labeling.labels import make_labels
from ..sentiment.base import MARKET
from .technical import compute_indicators

# Columns that are targets/metadata/raw-price, never used as predictors.
# NB: 'fwd_' (not 'ret_') for forward returns so we don't accidentally exclude
# legitimate return features (ret_1, ret_mean_5, ...). 'px_' holds raw prices the
# backtester needs but the model must not see.
NON_FEATURE_PREFIXES = ("fwd_", "theta_", "label_", "px_")


def sentiment_wide_for_ticker(
    sent_tidy: pd.DataFrame, ticker: str, calendar: pd.DatetimeIndex
) -> pd.DataFrame:
    """Pivot tidy sentiment to a wide per-ticker frame aligned to `calendar`.

    Market-wide signals (ticker == MARKET) are broadcast to this ticker; per-ticker
    signals are selected for it. Signal names don't collide across the two.
    """
    if sent_tidy is None or sent_tidy.empty:
        return pd.DataFrame(index=calendar)
    sub = sent_tidy[sent_tidy["ticker"].isin([MARKET, ticker])]
    if sub.empty:
        return pd.DataFrame(index=calendar)
    wide = sub.pivot_table(index="date", columns="signal", values="value", aggfunc="last")
    wide = align_daily(wide, calendar)  # ffill onto trading days
    wide.columns = [f"sent_{c}" for c in wide.columns]
    return wide


def _add_lags_and_rolling(base: pd.DataFrame, cfg: FeaturesConfig) -> pd.DataFrame:
    parts = [base]
    for k in cfg.lags:
        parts.append(base.shift(k).add_suffix(f"_lag{k}"))
    if "ret_1" in base.columns:
        for w in cfg.rolling_windows:
            parts.append(base["ret_1"].rolling(w).mean().rename(f"ret_mean_{w}"))
            parts.append(base["ret_1"].rolling(w).std().rename(f"ret_std_{w}"))
    return pd.concat(parts, axis=1)


def build_feature_matrix(
    ohlcv: pd.DataFrame,
    sent_tidy: pd.DataFrame | None,
    ticker: str,
    features_cfg: FeaturesConfig,
    labeling_cfg: LabelingConfig,
    include_sentiment: bool = True,
) -> pd.DataFrame:
    """Full modelling table for one ticker: predictors + label columns, indexed by date.

    ``include_sentiment=False`` drops the sentiment block — this is exactly the switch
    the ablation study uses to build the "no-sentiment" baseline from the same code.
    """
    calendar = pd.DatetimeIndex(ohlcv.index)
    tech = compute_indicators(ohlcv, features_cfg)
    base = tech
    if include_sentiment:
        sent = sentiment_wide_for_ticker(sent_tidy, ticker, calendar)
        base = tech.join(sent, how="left")
    feats = _add_lags_and_rolling(base, features_cfg)
    labels = make_labels(ohlcv["close"], labeling_cfg)
    full = feats.join(labels)
    # raw close for the backtester (non-feature; excluded via 'px_' prefix)
    full.insert(0, "px_close", ohlcv["close"].reindex(full.index))
    full.insert(0, "ticker", ticker)
    return full


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Predictor columns = everything except ticker + label/target/theta/raw-price."""
    return [
        c
        for c in df.columns
        if c != "ticker" and not c.startswith(NON_FEATURE_PREFIXES)
    ]
