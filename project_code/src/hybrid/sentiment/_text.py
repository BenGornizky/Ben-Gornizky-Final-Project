"""Shared helper: aggregate per-headline scores to a daily per-ticker sentiment series."""
from __future__ import annotations

import pandas as pd


def daily_text_sentiment(text_df: pd.DataFrame, scores, signal_name: str) -> pd.DataFrame:
    """[date, ticker, text] + per-row scores -> tidy [date, ticker, signal, value] (daily mean)."""
    df = text_df[["date", "ticker"]].copy()
    df["value"] = list(scores)
    g = df.groupby(["date", "ticker"], as_index=False)["value"].mean()
    g["signal"] = signal_name
    return g[["date", "ticker", "signal", "value"]]
