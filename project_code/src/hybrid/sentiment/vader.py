"""VADER news/social sentiment (Tier C). Lightweight, CPU-trivial, lexicon-based.

Scores each headline's compound polarity and averages to a daily per-ticker signal.
Reads FNSPID news by default (if present); or pass a ``[date, ticker, text]`` frame to
demonstrate on any dated corpus. Degrades gracefully if no text is available.
"""
from __future__ import annotations

import pandas as pd

from .base import SentimentSource
from ._text import daily_text_sentiment


class VaderSource(SentimentSource):
    name, tier = "vader", "C"

    def __init__(self, text_df: pd.DataFrame | None = None):
        self._text = text_df

    def _load_text(self, tickers: list[str]) -> pd.DataFrame | None:
        if self._text is not None:
            return self._text
        try:
            from ..data.news import load_fnspid

            return load_fnspid(tickers).rename(columns={"headline": "text"})
        except Exception as e:  # noqa: BLE001 — FNSPID absent is expected in the demo
            print(f"[vader] no text corpus ({type(e).__name__}); skipping (Tier-C, optional)")
            return None

    def fetch(self, tickers, start, end):
        text = self._load_text(tickers)
        if text is None or text.empty:
            return pd.DataFrame(columns=["date", "ticker", "signal", "value"])
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

        an = SentimentIntensityAnalyzer()
        scores = text["text"].astype(str).map(lambda t: an.polarity_scores(t)["compound"])
        return self.validate(daily_text_sentiment(text, scores, "vader_sent"))
