"""THE defense artifact: proof the feature pipeline cannot see the future.

Core guarantee (truncation invariance): the feature row at day t is identical whether
computed from the full history or from history *truncated at t*. If any feature peeked
at t+1.., truncating would change the row and the test would fail.

Positive control: the *labels* are forward-looking by construction, so truncating at t
DOES change them (defined -> NaN). This proves the truncation test is actually capable
of detecting future-dependence — it is not vacuously passing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from hybrid.config import load_config
from hybrid.features.merge import build_feature_matrix, feature_columns
from hybrid.sentiment.base import MARKET


def _synth_ohlcv(n: int = 900, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n)
    rets = rng.normal(0.0003, 0.015, n)
    close = 100.0 * np.exp(np.cumsum(rets))
    high = close * (1.0 + np.abs(rng.normal(0, 0.005, n)))
    low = close * (1.0 - np.abs(rng.normal(0, 0.005, n)))
    openp = close * (1.0 + rng.normal(0, 0.003, n))
    vol = rng.integers(1_000_000, 5_000_000, n).astype(float)
    df = pd.DataFrame(
        {"open": openp, "high": high, "low": low, "close": close, "volume": vol}, index=idx
    )
    df.index.name = "date"
    return df


def test_features_have_no_lookahead():
    cfg = load_config()
    ohlcv = _synth_ohlcv()
    full = build_feature_matrix(
        ohlcv, None, "SYN", cfg.features, cfg.labeling, include_sentiment=False
    )
    fcols = feature_columns(full)
    assert len(fcols) > 30  # sanity: features actually built

    for t_pos in (400, 600, 800):
        t = ohlcv.index[t_pos]
        truncated = build_feature_matrix(
            ohlcv.loc[:t], None, "SYN", cfg.features, cfg.labeling, include_sentiment=False
        )
        a = full.loc[t, fcols].astype(float)
        b = truncated.loc[t, fcols].astype(float)
        # NaN==NaN is treated as equal by assert_series_equal
        pd.testing.assert_series_equal(a, b, check_names=False, rtol=1e-9, atol=1e-12)


def _synth_sentiment(ohlcv: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Tidy synthetic sentiment: a market-wide signal + a per-ticker signal."""
    dates = ohlcv.index
    rng = np.random.default_rng(7)
    market = pd.DataFrame(
        {"date": dates, "ticker": MARKET, "signal": "vix", "value": 15 + 5 * rng.random(len(dates))}
    )
    per_ticker = pd.DataFrame(
        {"date": dates, "ticker": ticker, "signal": "skew_21", "value": rng.normal(size=len(dates))}
    )
    return pd.concat([market, per_ticker], ignore_index=True)


def test_features_with_sentiment_have_no_lookahead():
    """Truncation invariance through the FULL sentiment merge path (ffill + pivot + lags).

    Closes the gap the audit flagged: the core test used include_sentiment=False, so the
    sentiment integration was previously unverified for leakage.
    """
    cfg = load_config()
    ohlcv = _synth_ohlcv()
    sent = _synth_sentiment(ohlcv, "SYN")
    full = build_feature_matrix(ohlcv, sent, "SYN", cfg.features, cfg.labeling, include_sentiment=True)
    fcols = feature_columns(full)
    assert any(c.startswith("sent_") for c in fcols)  # sentiment features actually present

    for t_pos in (400, 600, 800):
        t = ohlcv.index[t_pos]
        sent_trunc = sent[sent["date"] <= t]
        truncated = build_feature_matrix(
            ohlcv.loc[:t], sent_trunc, "SYN", cfg.features, cfg.labeling, include_sentiment=True
        )
        a = full.loc[t, fcols].astype(float)
        b = truncated.loc[t, fcols].astype(float)
        pd.testing.assert_series_equal(a, b, check_names=False, rtol=1e-9, atol=1e-12)


def test_labels_do_use_future_positive_control():
    cfg = load_config()
    ohlcv = _synth_ohlcv()
    full = build_feature_matrix(
        ohlcv, None, "SYN", cfg.features, cfg.labeling, include_sentiment=False
    )
    t = ohlcv.index[800]
    truncated = build_feature_matrix(
        ohlcv.loc[:t], None, "SYN", cfg.features, cfg.labeling, include_sentiment=False
    )
    # Defined on full history, but undefined once the series ends at t -> proves the
    # label looks ahead, so the truncation test above is a meaningful guarantee.
    assert not np.isnan(full.loc[t, "label_short"])
    assert np.isnan(truncated.loc[t, "label_short"])
