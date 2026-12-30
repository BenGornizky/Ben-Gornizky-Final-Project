"""LSTM directional classifier (deep arm). Requires the `deep` extra (torch)."""
from __future__ import annotations

from .base import BaseDirectionalModel
from .deep import SequenceClassifier


def _lstm_net(n_features: int, hidden: int = 48):
    import torch
    from torch import nn

    class LSTMNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
            self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(hidden, 3))

        def forward(self, x):  # x: (batch, seq_len, features)
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :])  # last timestep

    return LSTMNet()


def make_lstm(seed: int = 42, hidden: int = 48, seq_len: int = 10, epochs: int = 15,
              **_) -> BaseDirectionalModel:
    return SequenceClassifier(lambda f: _lstm_net(f, hidden), seq_len=seq_len,
                              epochs=epochs, seed=seed)
