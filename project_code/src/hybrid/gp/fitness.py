"""Fitness for evolved trading rules: in-sample risk-adjusted return, minus complexity.

A rule's raw performance is the Sharpe (or Sortino) of the strategy it implies on the
**training** window, net of costs — evaluated through the exact same backtest engine the
ML models use, so GP and ML are judged on identical, realistic terms. The parsimony
penalty (and the depth cap in evolve.py) fight bloat, keeping rules readable.
"""
from __future__ import annotations

import pandas as pd

from ..backtest.engine import backtest_positions
from ..config import CostsConfig
from ..evaluation.returns import sharpe, sortino


def strategy_performance(
    signal: pd.Series, close: pd.Series, costs: CostsConfig, metric: str = "sharpe"
) -> float:
    """Risk-adjusted return of a boolean/position signal on `close`, net of costs.

    Returns 0.0 for a rule that never enters the market (nothing to reward).
    """
    if signal.abs().sum() == 0:
        return 0.0
    res = backtest_positions(signal, close, costs)
    return sortino(res.net_returns) if metric == "sortino" else sharpe(res.net_returns)
