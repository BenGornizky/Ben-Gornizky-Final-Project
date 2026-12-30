"""The proposal's bespoke evaluation metrics.

- **Information ratio** — active return vs a benchmark, per unit of tracking error.
- **Complexity-adjusted return** — InfoRatio ÷ average GP tree depth: rewards edge that
  comes from *simple* rules, directly encoding the "interpretability is a goal" claim.
- **Sentiment-weighted profitability** — risk-adjusted return during high-fear periods
  (top-quantile VIX), testing whether the psychological layer earns its keep exactly when
  investor psychology dominates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .returns import TRADING_DAYS, sharpe


def information_ratio(strategy_ret: pd.Series, benchmark_ret: pd.Series, periods: int = TRADING_DAYS) -> float:
    active = (strategy_ret - benchmark_ret.reindex(strategy_ret.index)).dropna()
    te = active.std(ddof=1)
    if te == 0 or np.isnan(te):
        return 0.0
    return float(np.sqrt(periods) * active.mean() / te)


def complexity_adjusted_return(info_ratio: float, avg_tree_depth: float) -> float:
    """InfoRatio per unit of rule complexity (avg GP tree depth). Higher = simpler edge."""
    return float(info_ratio / max(avg_tree_depth, 1.0))


def sentiment_weighted_profit(
    net_returns: pd.Series, vix: pd.Series, high_quantile: float = 0.8
) -> dict[str, float]:
    """Sharpe during high-VIX (high-fear) vs calm periods — does the edge survive fear?"""
    vix_aligned = vix.reindex(net_returns.index).ffill()
    thresh = vix_aligned.quantile(high_quantile)
    high = net_returns[vix_aligned >= thresh]
    calm = net_returns[vix_aligned < thresh]
    return {
        "sharpe_high_fear": sharpe(high),
        "sharpe_calm": sharpe(calm),
        "vix_threshold": float(thresh),
        "n_high": int(len(high)),
    }
