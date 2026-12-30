"""OHLCV + VIX ingestion via yfinance.

yfinance uses an unofficial Yahoo endpoint that is rate-limited and can change
without notice, so we treat it as *fragile*: fetch once, cache to Parquet, and do
all downstream work offline. Prices are auto-adjusted (splits/dividends) so returns
are economically correct.
"""
from __future__ import annotations

import pandas as pd

from .. import paths
from ..config import DataConfig
from . import cache

OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]


def fetch_ohlcv(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Download one symbol's daily adjusted OHLCV. Index is tz-naive ``date``."""
    import yfinance as yf

    raw = yf.Ticker(ticker).history(
        start=start, end=end, interval="1d", auto_adjust=True, actions=False
    )
    if raw is None or raw.empty:
        raise RuntimeError(f"yfinance returned no data for {ticker!r} ({start}..{end})")
    raw = raw.rename(columns=str.lower)
    missing = [c for c in OHLCV_COLUMNS if c not in raw.columns]
    if missing:
        raise RuntimeError(f"{ticker!r} missing OHLCV columns: {missing}")
    df = raw.loc[:, OHLCV_COLUMNS].copy()
    idx = pd.DatetimeIndex(df.index)
    df.index = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
    df.index.name = "date"
    return df[~df.index.duplicated(keep="last")].sort_index()


def _all_symbols(data: DataConfig) -> list[str]:
    seen: list[str] = []
    for s in [*data.tickers, *data.benchmarks, data.vix_ticker]:
        if s not in seen:
            seen.append(s)
    return seen


def snapshot_prices(
    data: DataConfig, force: bool = False, snapshot_date: str | None = None
) -> dict[str, pd.DataFrame]:
    """Fetch (or load cached) OHLCV for every study ticker + benchmark + VIX.

    Returns a ``{symbol: DataFrame}`` map and caches each to
    ``data/raw/prices/<symbol>.parquet``. Pass ``force=True`` to re-download.
    """
    out: dict[str, pd.DataFrame] = {}
    for sym in _all_symbols(data):
        path = paths.RAW / "prices" / f"{cache.safe_name(sym)}.parquet"
        if path.exists() and not force:
            out[sym] = cache.load_df(path)
            continue
        df = fetch_ohlcv(sym, data.start, data.end)
        cache.save_df(
            df,
            path,
            meta={
                "source": "yfinance",
                "symbol": sym,
                "start": data.start,
                "end": data.end,
                "snapshot_date": snapshot_date,
            },
        )
        out[sym] = df
    return out


def close_panel(prices: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Wide close-price panel: index=date, columns=symbols. Used for regimes/benchmarks."""
    return pd.DataFrame({sym: df["close"] for sym, df in prices.items()}).sort_index()
