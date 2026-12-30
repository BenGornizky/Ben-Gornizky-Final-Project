"""P3 tests: the backtest applies execution lag and charges costs (no free trades)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from hybrid.config import CostsConfig
from hybrid.backtest.baselines import buy_and_hold
from hybrid.backtest.engine import backtest_positions


def _prices(n=50, seed=0):
    rng = np.random.default_rng(seed)
    close = pd.Series(
        100 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, n))),
        index=pd.bdate_range("2021-01-01", periods=n),
    )
    return close


def test_execution_lag_defers_entry_one_bar():
    close = _prices()
    # signal long only on a single day t (index 10); with lag=1 it is *held* on day 11
    sig = pd.Series(0.0, index=close.index)
    sig.iloc[10] = 1.0
    costs = CostsConfig(commission_bps=0, slippage_bps=0, execution_lag=1)
    res = backtest_positions(sig, close, costs)
    # earns day-11 return, not day-10 return
    assert res.positions.iloc[11] == 1.0
    assert res.positions.iloc[10] == 0.0
    assert np.isclose(res.net_returns.iloc[11], close.pct_change().iloc[11])


def test_costs_reduce_returns_and_penalize_churn():
    close = _prices()
    # alternating signal -> maximum churn
    sig = pd.Series([1.0 if i % 2 == 0 else 0.0 for i in range(len(close))], index=close.index)
    free = backtest_positions(sig, close, CostsConfig(commission_bps=0, slippage_bps=0))
    costly = backtest_positions(sig, close, CostsConfig(commission_bps=10, slippage_bps=10))
    # churny strategy pays a lot; net equity must be strictly lower with costs
    assert costly.equity.iloc[-1] < free.equity.iloc[-1]
    assert costly.costs.sum() > 0


def test_buy_and_hold_matches_price_return():
    close = _prices()
    costs = CostsConfig(commission_bps=0, slippage_bps=0, execution_lag=1)
    res = backtest_positions(buy_and_hold(close.index), close, costs)
    # held from bar 1 onward; the compounded bar returns telescope to close[-1]/close[0]
    # (the first realizable return, close[1]/close[0], is captured — not missed).
    expected = close.iloc[-1] / close.iloc[0] - 1.0
    assert np.isclose(res.total_return, expected, rtol=1e-6)
