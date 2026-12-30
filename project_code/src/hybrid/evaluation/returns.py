"""Return-based performance metrics (hand-rolled, transparent).

Hand-rolled rather than pulled from a library so every number is defensible line by
line in the thesis. All ratios are annualised with 252 trading days. quantstats is
used later (P6) only for the pretty tear-sheet figures, not the headline numbers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def sharpe(returns: pd.Series, rf: float = 0.0, periods: int = TRADING_DAYS) -> float:
    """Annualized Sharpe. ``rf`` is an ANNUAL risk-free rate (converted to per-period)."""
    r = returns.dropna() - rf / periods
    sd = r.std(ddof=1)
    if sd == 0 or np.isnan(sd):
        return 0.0
    return float(np.sqrt(periods) * r.mean() / sd)


def sortino(returns: pd.Series, rf: float = 0.0, periods: int = TRADING_DAYS) -> float:
    """Annualized Sortino. ``rf`` is an ANNUAL risk-free rate (converted to per-period).

    Downside deviation uses the standard definition: root-mean-square of the *negative
    parts* over **all** periods (positive periods contribute 0), i.e.
    ``sqrt(mean(min(r, 0)^2))`` — not the mean over only negative observations.
    """
    r = returns.dropna() - rf / periods
    downside = np.minimum(r.to_numpy(), 0.0)
    dd = float(np.sqrt(np.mean(downside**2))) if len(r) else 0.0
    if dd == 0 or np.isnan(dd):
        return 0.0
    return float(np.sqrt(periods) * r.mean() / dd)


def max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    running_max = equity.cummax()
    return float((equity / running_max - 1.0).min())


def cagr(equity: pd.Series, periods: int = TRADING_DAYS) -> float:
    if len(equity) < 2 or equity.iloc[0] <= 0:
        return 0.0
    years = len(equity) / periods
    return float(equity.iloc[-1] ** (1.0 / years) - 1.0)


def summarize(net_returns: pd.Series, equity: pd.Series | None = None) -> dict[str, float]:
    """One-stop metric bundle for a strategy's net-return series."""
    net = net_returns.dropna()
    if equity is None:
        equity = (1.0 + net).cumprod()
    return {
        "total_return": float(equity.iloc[-1] - 1.0) if len(equity) else 0.0,
        "cagr": cagr(equity),
        "sharpe": sharpe(net),
        "sortino": sortino(net),
        "max_drawdown": max_drawdown(equity),
        "hit_rate": float((net > 0).mean()) if len(net) else 0.0,
        "n_bars": int(len(net)),
    }
