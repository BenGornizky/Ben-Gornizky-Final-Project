"""Trading-calendar alignment.

We define the trading calendar as the set of dates on which the market benchmark
actually traded (the index of SPY's price series). Every other series — weekly
Fear & Greed, weekly Google Trends, sparse news sentiment — is reindexed onto this
calendar and forward-filled, so a value is only ever carried *forward* in time
(never backward), which keeps alignment leakage-free.
"""
from __future__ import annotations

import pandas as pd


def trading_calendar(reference: pd.DataFrame | pd.Series) -> pd.DatetimeIndex:
    """Trading days = the sorted, unique dates present in a reference price series."""
    idx = pd.DatetimeIndex(reference.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx.normalize().unique().sort_values()


def align_daily(
    frame: pd.DataFrame | pd.Series,
    calendar: pd.DatetimeIndex,
    method: str = "ffill",
    limit: int | None = None,
) -> pd.DataFrame | pd.Series:
    """Reindex a date-indexed frame onto ``calendar``.

    Forward-fill only (``method='ffill'``): a lower-frequency reading (e.g. a weekly
    index published Monday) is carried forward to later trading days but never
    back-filled onto earlier ones. ``limit`` caps how many days a stale value persists.
    """
    idx = pd.DatetimeIndex(frame.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    frame = frame.copy()
    frame.index = idx.normalize()
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    out = frame.reindex(calendar)
    if method == "ffill":
        out = out.ffill(limit=limit)
    return out
