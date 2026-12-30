"""Instantiate the enabled sentiment sources and collect them into one tidy frame.

This is the single place that knows how a config entry (``name`` + ``params``) maps
to a concrete :class:`SentimentSource`. Sources that fail (network, missing optional
file) are skipped with a message rather than crashing the run — sentiment is designed
to degrade gracefully, which is also the honest-data story in the thesis.
"""
from __future__ import annotations

import pandas as pd

from ..config import ProjectConfig
from .base import TIDY_COLUMNS, SentimentSource
from .finbert import FinBERTSource
from .market_implied import (
    BehavioralSource,
    FearGreedSource,
    PutCallSource,
    VixSource,
)
from .vader import VaderSource

# Google Trends is snapshot-only/optional (Tier B); warn (don't crash) if enabled here.
_DEFERRED = {"google_trends"}


def build_sources(cfg: ProjectConfig, prices: dict[str, pd.DataFrame]) -> list[SentimentSource]:
    enabled = {s.name: s for s in cfg.sentiment.enabled_sources()}
    sources: list[SentimentSource] = []

    if "vix" in enabled and (vix := prices.get(cfg.data.vix_ticker)) is not None:
        sources.append(VixSource(vix))
    if "fear_greed" in enabled:
        sources.append(FearGreedSource(cfg.data.start, cfg.data.end))
    if "put_call" in enabled:
        sources.append(PutCallSource())
    if "behavioral" in enabled:
        windows = enabled["behavioral"].params.get("windows", [21, 63])
        sources.append(BehavioralSource(prices, windows=windows))
    if "vader" in enabled:
        sources.append(VaderSource())
    if "finbert" in enabled:
        sources.append(FinBERTSource())

    for name in _DEFERRED & set(enabled):
        print(f"[sentiment] '{name}' enabled but wired in a later phase; skipping for now")
    return sources


def collect_sentiment(cfg: ProjectConfig, prices: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Run all enabled sources; return one validated tidy frame clipped to the window."""
    frames: list[pd.DataFrame] = []
    for src in build_sources(cfg, prices):
        try:
            f = src.fetch(cfg.data.tickers, cfg.data.start, cfg.data.end)
            if not f.empty:
                frames.append(f)
        except Exception as e:  # noqa: BLE001
            print(f"[sentiment] source {src.name!r} failed ({type(e).__name__}: {e}); skipping")
    if not frames:
        return pd.DataFrame(columns=TIDY_COLUMNS)
    out = pd.concat(frames, ignore_index=True)
    mask = (out["date"] >= pd.Timestamp(cfg.data.start)) & (out["date"] <= pd.Timestamp(cfg.data.end))
    return out.loc[mask].reset_index(drop=True)


def signal_summary(tidy: pd.DataFrame) -> pd.DataFrame:
    """Per-signal coverage summary (rows, date span) — handy for the data chapter."""
    if tidy.empty:
        return pd.DataFrame(columns=["signal", "n", "start", "end", "n_tickers"])
    g = tidy.groupby("signal")
    return pd.DataFrame(
        {
            "n": g.size(),
            "start": g["date"].min(),
            "end": g["date"].max(),
            "n_tickers": g["ticker"].nunique(),
        }
    ).reset_index()
