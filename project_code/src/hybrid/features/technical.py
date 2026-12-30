"""Technical indicators -> stationary, comparable features.

We deliberately transform raw indicators into **stationary** forms:
``close/SMA - 1`` instead of SMA, ``%B`` instead of the raw Bollinger bands,
``ATR/close`` instead of ATR. Two reasons:

1. ML models generalise better across tickers/time on scale-free features.
2. The GP later evolves *human-readable* rules; a threshold like "RSI < 30" or
   "close is 5% below its 50-day average" is interpretable, whereas "SMA < 148.2"
   is meaningless out of context.

All indicators use trailing windows only, so a feature at day t depends solely on
data up to and including day t (no lookahead).
"""
from __future__ import annotations

import pandas as pd
import pandas_ta_classic as pta

from ..config import FeaturesConfig


def _rsi(df: pd.DataFrame, p: dict) -> dict[str, pd.Series]:
    n = p.get("length", 14)
    return {f"rsi_{n}": pta.rsi(df["close"], length=n)}


def _macd(df: pd.DataFrame, p: dict) -> dict[str, pd.Series]:
    m = pta.macd(df["close"], fast=p.get("fast", 12), slow=p.get("slow", 26), signal=p.get("signal", 9))
    macd_line, macd_hist, macd_sig = m.iloc[:, 0], m.iloc[:, 1], m.iloc[:, 2]
    return {
        "macd_hist_norm": macd_hist / df["close"],
        "macd_diff_norm": (macd_line - macd_sig) / df["close"],
    }


def _atr(df: pd.DataFrame, p: dict) -> dict[str, pd.Series]:
    atr = pta.atr(df["high"], df["low"], df["close"], length=p.get("length", 14))
    return {"atr_pct": atr / df["close"]}


def _sma(df: pd.DataFrame, p: dict) -> dict[str, pd.Series]:
    n = p.get("length", 50)
    return {f"close_to_sma_{n}": df["close"] / pta.sma(df["close"], length=n) - 1.0}


def _ema(df: pd.DataFrame, p: dict) -> dict[str, pd.Series]:
    n = p.get("length", 20)
    return {f"close_to_ema_{n}": df["close"] / pta.ema(df["close"], length=n) - 1.0}


def _bbands(df: pd.DataFrame, p: dict) -> dict[str, pd.Series]:
    b = pta.bbands(df["close"], length=p.get("length", 20), std=p.get("std", 2.0))
    # columns: BBL, BBM, BBU, BBB (bandwidth), BBP (%b)
    return {"bb_pctb": b.iloc[:, 4], "bb_width": b.iloc[:, 3]}


def _adx(df: pd.DataFrame, p: dict) -> dict[str, pd.Series]:
    n = p.get("length", 14)
    a = pta.adx(df["high"], df["low"], df["close"], length=n)  # ADX, DMP, DMN
    return {f"adx_{n}": a.iloc[:, 0], "di_diff": a.iloc[:, 1] - a.iloc[:, 2]}


_BUILDERS = {
    "rsi": _rsi,
    "macd": _macd,
    "atr": _atr,
    "sma": _sma,
    "ema": _ema,
    "bbands": _bbands,
    "adx": _adx,
}


def compute_indicators(ohlcv: pd.DataFrame, cfg: FeaturesConfig) -> pd.DataFrame:
    """Build the stationary technical-feature frame for one ticker's OHLCV.

    Also adds two always-on primitives: 1-day return and relative volume.
    """
    feats: dict[str, pd.Series] = {}
    for name, params in cfg.indicators.items():
        builder = _BUILDERS.get(name)
        if builder is None:
            raise ValueError(f"unknown indicator {name!r}; known: {sorted(_BUILDERS)}")
        feats.update(builder(ohlcv, params))
    feats["ret_1"] = ohlcv["close"].pct_change()
    feats["vol_rel"] = ohlcv["volume"] / ohlcv["volume"].rolling(20).mean()
    out = pd.DataFrame(feats, index=ohlcv.index)
    out.index.name = "date"
    return out
