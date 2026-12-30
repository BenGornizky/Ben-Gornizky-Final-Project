"""Transformer-encoder directional classifier (deep arm). Requires the `deep` extra (torch)."""
from __future__ import annotations

from .base import BaseDirectionalModel
from .deep import SequenceClassifier


def _transformer_net(n_features: int, d_model: int = 48, nhead: int = 4, layers: int = 1):
    import torch
    from torch import nn

    class TransformerNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(n_features, d_model)
            enc = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=2 * d_model,
                batch_first=True, dropout=0.2,
            )
            self.encoder = nn.TransformerEncoder(enc, num_layers=layers)
            self.head = nn.Linear(d_model, 3)

        def forward(self, x):  # x: (batch, seq_len, features)
            h = self.encoder(self.proj(x))
            return self.head(h.mean(dim=1))  # mean-pool over the sequence

    return TransformerNet()


def make_transformer(seed: int = 42, d_model: int = 48, seq_len: int = 10, epochs: int = 15,
                     **_) -> BaseDirectionalModel:
    return SequenceClassifier(lambda f: _transformer_net(f, d_model), seq_len=seq_len,
                              epochs=epochs, seed=seed)
