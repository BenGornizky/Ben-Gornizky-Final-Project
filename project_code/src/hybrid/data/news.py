"""FNSPID financial-news loader (Tier C — the NLP-pipeline demonstration corpus).

FNSPID (Financial News + Stock Price Integration Dataset, 1999-2023, ~15.7M dated
headlines for S&P500 tickers) is the workhorse for demonstrating the FinBERT/VADER
pipeline over a long horizon. It is large, so we stream it in chunks and keep only
rows for the study tickers.

Obtain it once (not auto-downloaded — it is multi-GB):
    https://github.com/Zdong104/FNSPID_Financial_News_Dataset
    (also on Hugging Face). Place the CSV at data/external/fnspid.csv, or pass `path`.

The FinBERT/VADER scoring pass (heavy) can run once on a free Colab/Kaggle GPU; the
resulting daily per-ticker sentiment table is cached to Parquet and used offline.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .. import paths

# FNSPID column names vary slightly by release; map the ones we've seen to our schema.
_DATE_CANDIDATES = ["Date", "date", "publish_time", "Publish_time"]
_TICKER_CANDIDATES = ["Stock_symbol", "stock_symbol", "Symbol", "ticker"]
_TITLE_CANDIDATES = ["Article_title", "article_title", "Title", "title", "headline"]


def _pick(cols: list[str], candidates: list[str]) -> str | None:
    return next((c for c in candidates if c in cols), None)


def default_path() -> Path:
    return paths.EXTERNAL / "fnspid.csv"


def load_fnspid(
    tickers: list[str],
    path: str | Path | None = None,
    chunksize: int = 500_000,
) -> pd.DataFrame:
    """Stream FNSPID and return tidy news rows ``[date, ticker, headline]`` for `tickers`.

    Raises a clear, actionable error if the file is absent rather than failing cryptically.
    """
    path = Path(path) if path is not None else default_path()
    if not path.exists():
        raise FileNotFoundError(
            f"FNSPID not found at {path}. Download it once from "
            "https://github.com/Zdong104/FNSPID_Financial_News_Dataset and place the CSV there. "
            "See docs/learning/02_data_and_sentiment_strategy.md."
        )
    want = set(tickers)
    out: list[pd.DataFrame] = []
    for chunk in pd.read_csv(path, chunksize=chunksize, low_memory=False):
        dcol = _pick(list(chunk.columns), _DATE_CANDIDATES)
        tcol = _pick(list(chunk.columns), _TICKER_CANDIDATES)
        hcol = _pick(list(chunk.columns), _TITLE_CANDIDATES)
        if not (dcol and tcol and hcol):
            raise ValueError(f"FNSPID columns unrecognized: {list(chunk.columns)[:12]}")
        part = chunk.loc[chunk[tcol].isin(want), [dcol, tcol, hcol]].copy()
        if not part.empty:
            part.columns = ["date", "ticker", "headline"]
            out.append(part)
    if not out:
        return pd.DataFrame(columns=["date", "ticker", "headline"])
    df = pd.concat(out, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.tz_localize(None).dt.normalize()
    return df.dropna(subset=["date", "headline"]).reset_index(drop=True)
