"""FinBERT news sentiment (Tier C). Finance-tuned transformer; heavier than VADER.

Signal = P(positive) − P(negative) per headline, averaged to a daily per-ticker series.
The scoring pass is the expensive step, so results are cached to Parquet — score once
(ideally on a free Colab/Kaggle GPU over FNSPID) and reuse offline. Requires the `deep`
extra (torch + transformers); degrades gracefully if unavailable.
"""
from __future__ import annotations

import pandas as pd

from .. import paths
from ..data import cache
from .base import SentimentSource
from ._text import daily_text_sentiment

_MODEL = "ProsusAI/finbert"


class FinBERTSource(SentimentSource):
    name, tier = "finbert", "C"

    def __init__(self, text_df: pd.DataFrame | None = None, batch: int = 64, use_cache: bool = True):
        self._text = text_df
        self._batch = batch
        self._use_cache = use_cache

    def _load_text(self, tickers: list[str]) -> pd.DataFrame | None:
        if self._text is not None:
            return self._text
        try:
            from ..data.news import load_fnspid

            return load_fnspid(tickers).rename(columns={"headline": "text"})
        except Exception as e:  # noqa: BLE001
            print(f"[finbert] no text corpus ({type(e).__name__}); skipping (Tier-C, optional)")
            return None

    def fetch(self, tickers, start, end):
        cache_path = paths.INTERIM / "finbert_sentiment.parquet"
        if self._use_cache and cache_path.exists():
            return self.validate(cache.load_df(cache_path))

        text = self._load_text(tickers)
        if text is None or text.empty:
            return pd.DataFrame(columns=["date", "ticker", "signal", "value"])
        try:
            import torch
            from transformers import pipeline

            device = 0 if torch.cuda.is_available() else -1
            clf = pipeline("text-classification", model=_MODEL, top_k=None, device=device)
        except Exception as e:  # noqa: BLE001 — torch/transformers not installed
            print(f"[finbert] transformers/torch unavailable ({type(e).__name__}); "
                  "install with `uv sync --extra deep`. Skipping.")
            return pd.DataFrame(columns=["date", "ticker", "signal", "value"])

        texts = text["text"].astype(str).tolist()
        signed: list[float] = []
        for i in range(0, len(texts), self._batch):
            for row in clf(texts[i : i + self._batch], truncation=True, max_length=64):
                d = {r["label"].lower(): r["score"] for r in row}
                signed.append(d.get("positive", 0.0) - d.get("negative", 0.0))

        tidy = self.validate(daily_text_sentiment(text, signed, "finbert_sent"))
        if self._use_cache:
            cache.save_df(tidy, cache_path, meta={"source": "finbert", "model": _MODEL})
        return tidy
