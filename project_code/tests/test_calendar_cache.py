"""P1 tests: calendar alignment never back-fills (leakage guard) + cache round-trip."""
from __future__ import annotations

import numpy as np
import pandas as pd

from hybrid.data import cache
from hybrid.data.calendar import align_daily, trading_calendar


def test_cache_roundtrip(tmp_path):
    df = pd.DataFrame({"a": [1, 2, 3]}, index=pd.date_range("2020-01-01", periods=3))
    p = tmp_path / "sub" / "x.parquet"
    cache.save_df(df, p, meta={"source": "test"})
    assert p.exists() and p.with_suffix(".meta.json").exists()
    # Parquet does not persist the DatetimeIndex freq attribute; values are identical.
    pd.testing.assert_frame_equal(cache.load_df(p), df, check_freq=False)


def test_trading_calendar_normalizes_and_dedups():
    idx = pd.DatetimeIndex(["2020-01-03", "2020-01-02", "2020-01-02", "2020-01-06"])
    cal = trading_calendar(pd.Series(range(4), index=idx))
    assert list(cal) == list(pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"]))


def test_align_daily_forward_fills_only_no_backfill():
    # A weekly signal observed on Mondays; align onto a daily trading calendar.
    weekly = pd.Series(
        [10.0, 20.0],
        index=pd.to_datetime(["2020-01-06", "2020-01-13"]),  # two Mondays
    )
    calendar = pd.to_datetime(
        ["2020-01-03", "2020-01-06", "2020-01-08", "2020-01-13", "2020-01-15"]
    )
    out = align_daily(weekly, calendar)
    # Before the first observation -> NaN (never back-filled from the future)
    assert np.isnan(out.loc[pd.Timestamp("2020-01-03")])
    # Monday value carried forward to later trading days only
    assert out.loc[pd.Timestamp("2020-01-08")] == 10.0
    assert out.loc[pd.Timestamp("2020-01-15")] == 20.0


def test_safe_name():
    assert cache.safe_name("^VIX") == "VIX"
    assert cache.safe_name("BRK/B") == "BRK_B"
