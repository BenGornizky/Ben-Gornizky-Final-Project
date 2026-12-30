"""Walk-forward (out-of-sample) splitting for time series.

NEVER use random k-fold on a time series — it trains on the future to predict the
past. Instead we walk forward: train on a block, leave an **embargo gap**, then test
on the next block; slide and repeat.

The embargo (>= the max prediction horizon) purges the boundary so a training label
that looks h days ahead cannot overlap the test window. This is the linchpin of
methodological validity; see tests/test_walkforward.py.

    train ──────────────┐  embargo  ┌─ test ─┐
    [0 .............. E-1]  (gap g)   [S .. S+m)
    with S = E + g, so every test index > every train index and the gap is >= g.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import WalkForwardConfig


@dataclass(frozen=True)
class Fold:
    """One walk-forward split, as positional indices into the series."""

    train_idx: np.ndarray
    test_idx: np.ndarray

    def slice(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        return df.iloc[self.train_idx], df.iloc[self.test_idx]


def walk_forward_folds(n: int, cfg: WalkForwardConfig) -> list[Fold]:
    """Generate folds over ``n`` time-ordered rows.

    * expanding: train grows from row 0 each fold.
    * rolling:   train is a fixed-length trailing window of ``train_min`` rows.
    """
    folds: list[Fold] = []
    test_start = cfg.train_min + cfg.embargo
    while test_start < n:
        train_end = test_start - cfg.embargo  # exclusive
        train_start = 0 if cfg.scheme == "expanding" else max(0, train_end - cfg.train_min)
        test_stop = min(test_start + cfg.test_size, n)
        if train_end - train_start < 1 or test_stop - test_start < 1:
            break
        folds.append(
            Fold(
                train_idx=np.arange(train_start, train_end),
                test_idx=np.arange(test_start, test_stop),
            )
        )
        test_start += cfg.step
    return folds


def concat_oos(pieces: list[pd.Series]) -> pd.Series:
    """Concatenate per-fold out-of-sample series into one, sorted by date, deduped."""
    if not pieces:
        return pd.Series(dtype="float64")
    s = pd.concat(pieces)
    return s[~s.index.duplicated(keep="first")].sort_index()
