"""The pluggable interface every psychological/sentiment source implements.

Design goal: adding or removing a signal is a *config* edit, not a code change.
Each source returns a **tidy** frame with exactly these columns::

    date   (datetime64[ns], tz-naive, trading-day aligned upstream)
    ticker (str; use MARKET for market-wide signals like VIX / Fear & Greed)
    signal (str; e.g. "vix", "fear_greed", "finbert_sent")
    value  (float)

Keeping the schema uniform lets ``sentiment.aggregate`` pivot every source the
same way and lets ``features.merge`` lag them uniformly (no lookahead).
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd

#: Sentinel ticker for signals that describe the whole market, not one name.
MARKET = "__MARKET__"

#: The exact column contract every source must return.
TIDY_COLUMNS = ["date", "ticker", "signal", "value"]


class SentimentSource(ABC):
    """Abstract base for a psychological-signal provider.

    Subclasses set ``name`` and ``tier`` and implement :meth:`fetch`.
    """

    #: short identifier, e.g. "vix"
    name: str = "base"
    #: data-reliability tier, one of "A" | "B" | "C" (see docs/learning/02)
    tier: str = "A"

    @abstractmethod
    def fetch(self, tickers: list[str], start: str, end: str) -> pd.DataFrame:
        """Return a tidy frame with columns :data:`TIDY_COLUMNS`.

        Implementations should read from ``data/raw`` / ``data/external`` snapshots
        rather than hitting the network, so results are reproducible.
        """

    @staticmethod
    def validate(df: pd.DataFrame) -> pd.DataFrame:
        """Assert the tidy contract and normalise dtypes/order."""
        missing = set(TIDY_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"sentiment frame missing columns {missing}")
        out = df.loc[:, TIDY_COLUMNS].copy()
        out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None)
        out["ticker"] = out["ticker"].astype(str)
        out["signal"] = out["signal"].astype(str)
        out["value"] = pd.to_numeric(out["value"], errors="coerce")
        return out.dropna(subset=["value"]).reset_index(drop=True)
