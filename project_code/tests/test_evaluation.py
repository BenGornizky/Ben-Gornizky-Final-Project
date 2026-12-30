"""P6 tests: classification metrics, regime labelling, custom metrics, pattern event study."""
from __future__ import annotations

import numpy as np
import pandas as pd

from hybrid.evaluation.classification import confusion, directional_metrics
from hybrid.evaluation.custom_metrics import (
    complexity_adjusted_return,
    information_ratio,
    sentiment_weighted_profit,
)
from hybrid.evaluation.patterns import detect_cup_and_handle, event_study
from hybrid.evaluation.regimes import label_regimes


def test_directional_metrics_perfect_and_confusion():
    y = pd.Series([-1, 0, 1, 1, -1, 0], dtype=float)
    m = directional_metrics(y, y.copy())
    assert m["f1_macro"] == 1.0 and m["directional_acc"] == 1.0 and m["n"] == 6
    cm = confusion(y, y.copy())
    assert cm.shape == (3, 3) and int(cm.to_numpy().trace()) == 6


def test_regimes_detects_bull_and_bear():
    # rising then falling trend -> both bull and bear labels should appear
    up = np.linspace(100, 200, 300)
    down = np.linspace(200, 100, 300)
    close = pd.Series(np.concatenate([up, down]), index=pd.bdate_range("2015-01-01", periods=600))
    reg = label_regimes(close, ma_window=100, slope_window=20)
    assert "bull" in set(reg) and "bear" in set(reg)


def test_custom_metrics_run():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2019-01-01", periods=300)
    strat = pd.Series(rng.normal(0.0005, 0.01, 300), index=idx)
    bench = pd.Series(rng.normal(0.0004, 0.01, 300), index=idx)
    ir = information_ratio(strat, bench)
    assert np.isfinite(ir)
    assert complexity_adjusted_return(ir, avg_tree_depth=4.0) == ir / 4.0
    vix = pd.Series(15 + 10 * rng.random(300), index=idx)
    sw = sentiment_weighted_profit(strat, vix, high_quantile=0.8)
    assert {"sharpe_high_fear", "sharpe_calm", "n_high"}.issubset(sw)


def test_cup_and_handle_runs_and_event_study_is_safe():
    rng = np.random.default_rng(1)
    close = pd.Series(
        100 * np.exp(np.cumsum(rng.normal(0, 0.01, 500))),
        index=pd.bdate_range("2016-01-01", periods=500),
    )
    events = detect_cup_and_handle(close)
    assert isinstance(events, list)
    res = event_study(close, events, horizon=10)
    assert "n_events" in res  # gracefully handles any event count


def test_cup_and_handle_is_causal():
    # Each detected breakout must also be detected from data that ends at that bar,
    # i.e. event selection does not depend on prices after the breakout.
    rng = np.random.default_rng(3)
    t = np.arange(900)
    base = 100 + 25 * np.cos(2 * np.pi * t / 120)  # repeated rounded bases
    close = pd.Series(base * np.exp(np.cumsum(rng.normal(0, 0.004, 900))),
                      index=pd.bdate_range("2014-01-01", periods=900))
    events = detect_cup_and_handle(close)
    assert events, "synthetic series should produce at least one breakout"
    for ev in events:
        pos = close.index.get_loc(ev)
        assert ev in detect_cup_and_handle(close.iloc[: pos + 1])
