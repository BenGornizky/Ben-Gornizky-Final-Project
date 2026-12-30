"""Sequence-model scaffolding for the deep-learning arm (LSTM / Transformer).

Secondary to LightGBM (tree ensembles usually match or beat deep nets on tabular
financial features), but included for completeness and comparison. torch is an optional
dependency — imported lazily so the rest of the package works without it
(`uv sync --extra deep` to enable).

Leakage discipline is preserved: the preprocessor is fit per training fold; sequences
for day t use only days <= t (the warm-up is edge-padded with the earliest available
row, never future data).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..features.scaling import make_preprocessor
from .base import BaseDirectionalModel

_TO_INTERNAL = {-1.0: 0, 0.0: 1, 1.0: 2}


def make_sequences(X: np.ndarray, seq_len: int) -> np.ndarray:
    """(n, f) -> (n, seq_len, f); the first seq_len-1 rows are edge-padded (past only)."""
    n, f = X.shape
    pad = np.repeat(X[:1], seq_len - 1, axis=0) if seq_len > 1 else np.empty((0, f))
    Xp = np.vstack([pad, X])
    return np.stack([Xp[i : i + seq_len] for i in range(n)])


class SequenceClassifier(BaseDirectionalModel):
    """Trains a torch sequence net (built by ``module_factory(n_features) -> nn.Module``)."""

    def __init__(
        self, module_factory, seq_len: int = 10, epochs: int = 15, lr: float = 1e-3,
        batch: int = 128, seed: int = 42,
    ):
        self.module_factory = module_factory
        self.seq_len = seq_len
        self.epochs = epochs
        self.lr = lr
        self.batch = batch
        self.seed = seed
        self.pre = make_preprocessor()
        self._module = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "SequenceClassifier":
        import torch
        from torch import nn

        torch.manual_seed(self.seed)
        Xs = np.asarray(self.pre.fit_transform(X), dtype="float32")
        seq = make_sequences(Xs, self.seq_len)
        y_int = y.astype(float).map(_TO_INTERNAL).astype(int).to_numpy()

        # class weights (inverse frequency) to counter neutral-heavy imbalance
        counts = np.bincount(y_int, minlength=3).astype("float32")
        weights = torch.tensor((counts.sum() / np.maximum(counts, 1.0)), dtype=torch.float32)

        self._module = self.module_factory(Xs.shape[1])
        opt = torch.optim.Adam(self._module.parameters(), lr=self.lr)
        loss_fn = nn.CrossEntropyLoss(weight=weights)
        Xt = torch.tensor(seq)
        yt = torch.tensor(y_int, dtype=torch.long)

        self._module.train()
        n = len(Xt)
        rng = np.random.default_rng(self.seed)
        for _ in range(self.epochs):
            for start in range(0, n, self.batch):
                idx = rng.permutation(n)[start : start + self.batch]
                opt.zero_grad()
                loss = loss_fn(self._module(Xt[idx]), yt[idx])
                loss.backward()
                opt.step()
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        import torch

        Xs = np.asarray(self.pre.transform(X), dtype="float32")
        seq = torch.tensor(make_sequences(Xs, self.seq_len))
        self._module.eval()
        with torch.no_grad():
            logits = self._module(seq)
            proba = torch.softmax(logits, dim=1).numpy()
        return proba  # columns already in CLASS_ORDER (-1,0,1) == internal 0,1,2
