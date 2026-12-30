"""Tier-A psychological signals: market-implied fear/greed + behavioral price stats.

These are the *only* sentiment signals available reliably and free across the full
~10-year horizon, so they form the arm of the ablation study. Two flavors:

* **Market-wide** (ticker = MARKET, broadcast to every stock): VIX level/change,
  CNN Fear & Greed, CBOE put/call ratio (if a local CSV is supplied).
* **Per-ticker behavioral proxies** computed from each stock's own price action:
  rolling return skew & kurtosis (crash/greed asymmetry), drawdown depth (pain),
  and up/down volume ratio (buying vs selling pressure).

All values are computed from trailing windows only; the feature merge lags them
before prediction, so nothing here can leak future information.
"""
from __future__ import annotations

import pandas as pd

from .. import paths
from ..data import cache, fear_greed
from .base import MARKET, SentimentSource


def _tidy(dates, ticker: str, signal: str, values) -> pd.DataFrame:
    return pd.DataFrame({"date": dates, "ticker": ticker, "signal": signal, "value": values})


class VixSource(SentimentSource):
    name, tier = "vix", "A"

    def __init__(self, vix_df: pd.DataFrame):
        self._vix = vix_df

    def fetch(self, tickers, start, end):
        close = self._vix["close"]
        frames = [
            _tidy(close.index, MARKET, "vix", close.to_numpy()),
            _tidy(close.index, MARKET, "vix_chg", close.pct_change().to_numpy()),
            # z-score of VIX vs its own trailing year: "how fearful vs normal"
            _tidy(
                close.index,
                MARKET,
                "vix_z",
                ((close - close.rolling(252).mean()) / close.rolling(252).std()).to_numpy(),
            ),
        ]
        return self.validate(pd.concat(frames, ignore_index=True))


class FearGreedSource(SentimentSource):
    name, tier = "fear_greed", "A"

    def __init__(self, start: str, end: str):
        self._start, self._end = start, end

    def fetch(self, tickers, start, end):
        fg = fear_greed.load_or_fetch(self._start, self._end)
        if fg.empty:
            return pd.DataFrame(columns=["date", "ticker", "signal", "value"])
        return self.validate(_tidy(fg["date"], MARKET, "fear_greed", fg["value"].to_numpy()))


class PutCallSource(SentimentSource):
    """CBOE total put/call ratio, if a local CSV (date,value) is provided.

    A high put/call ratio = defensive/fearful positioning (contrarian bullish).
    Free reliable history is not scriptable, so this source is optional: absent the
    CSV it yields nothing and the pipeline continues.
    """

    name, tier = "put_call", "A"

    def fetch(self, tickers, start, end):
        p = paths.EXTERNAL / "cboe_putcall.csv"
        if not p.exists():
            print("[put_call] data/external/cboe_putcall.csv not found; skipping (optional)")
            return pd.DataFrame(columns=["date", "ticker", "signal", "value"])
        df = pd.read_csv(p)
        df.columns = [c.lower() for c in df.columns]
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
        return self.validate(_tidy(df["date"], MARKET, "put_call", df["value"].to_numpy()))


class BehavioralSource(SentimentSource):
    """Per-ticker behavioral proxies from price/volume action."""

    name, tier = "behavioral", "A"

    def __init__(self, prices: dict[str, pd.DataFrame], windows=(21, 63)):
        self._prices = prices
        self._windows = tuple(windows)

    def fetch(self, tickers, start, end):
        frames: list[pd.DataFrame] = []
        for tk in tickers:
            df = self._prices.get(tk)
            if df is None or df.empty:
                continue
            close = df["close"]
            vol = df["volume"]
            ret = close.pct_change()
            up_vol = vol.where(ret > 0, 0.0)
            dn_vol = vol.where(ret < 0, 0.0)
            for w in self._windows:
                roll_max = close.rolling(w).max()
                frames.extend(
                    [
                        _tidy(close.index, tk, f"skew_{w}", ret.rolling(w).skew().to_numpy()),
                        _tidy(close.index, tk, f"kurt_{w}", ret.rolling(w).kurt().to_numpy()),
                        _tidy(close.index, tk, f"maxdd_{w}", (close / roll_max - 1.0).to_numpy()),
                        _tidy(
                            close.index,
                            tk,
                            f"upvol_{w}",
                            (
                                up_vol.rolling(w).sum() / (dn_vol.rolling(w).sum() + 1.0)
                            ).to_numpy(),
                        ),
                    ]
                )
        if not frames:
            return pd.DataFrame(columns=["date", "ticker", "signal", "value"])
        return self.validate(pd.concat(frames, ignore_index=True))
