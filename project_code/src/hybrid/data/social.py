"""Static social-media dump loader (Tier C — bounded case study only).

Free historical social sentiment at 10-year depth does not exist (X API is paid;
Pushshift is deprecated). We therefore treat social sentiment as a *bounded,
explicitly-scoped case study* over a static dated dump you provide once — e.g. a
Kaggle r/wallstreetbets or financial-tweets export placed at
``data/external/social.csv`` with columns [date, text] (optional [ticker]).

This is deliberately NOT a 10-year signal; the thesis frames it as a methodology
demonstration, not a headline result. See docs/learning/02.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .. import paths


def default_path() -> Path:
    return paths.EXTERNAL / "social.csv"


def load_social_dump(path: str | Path | None = None) -> pd.DataFrame:
    """Return ``[date, ticker, text]`` (ticker optional -> filled with '__MARKET__')."""
    path = Path(path) if path is not None else default_path()
    if not path.exists():
        raise FileNotFoundError(
            f"Social dump not found at {path}. Provide a static dated export "
            "(columns: date, text[, ticker]) for the bounded social case study. "
            "See docs/learning/02_data_and_sentiment_strategy.md."
        )
    df = pd.read_csv(path)
    df.columns = [c.lower() for c in df.columns]
    if "date" not in df.columns or "text" not in df.columns:
        raise ValueError(f"social dump needs columns [date, text]; got {list(df.columns)}")
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.tz_localize(None).dt.normalize()
    if "ticker" not in df.columns:
        df["ticker"] = "__MARKET__"
    return df.dropna(subset=["date", "text"])[["date", "ticker", "text"]].reset_index(drop=True)
