"""Tests for the deep-learning arm (torch, skipped if absent) and the VADER NLP source."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def test_vader_source_on_synthetic_text():
    from hybrid.sentiment.vader import VaderSource

    text = pd.DataFrame(
        {
            "date": pd.to_datetime(["2022-01-03", "2022-01-03", "2022-01-04"]),
            "ticker": ["AAPL", "AAPL", "MSFT"],
            "text": ["record profit, shares surge", "fraud probe, stock crashes", "steady growth"],
        }
    )
    out = VaderSource(text_df=text).fetch(["AAPL", "MSFT"], "2022-01-01", "2022-01-31")
    assert list(out.columns) == ["date", "ticker", "signal", "value"]
    assert (out["signal"] == "vader_sent").all()
    assert len(out) == 2  # aggregated to daily per-ticker


def test_deep_models_produce_valid_probabilities():
    pytest.importorskip("torch")
    from hybrid.models.lstm import make_lstm
    from hybrid.models.transformer import make_transformer

    rng = np.random.default_rng(0)
    n, feats = 200, ["f0", "f1", "f2", "f3"]
    idx = pd.bdate_range("2019-01-01", periods=n)
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=feats, index=idx)
    y = pd.Series(rng.choice([-1.0, 0.0, 1.0], n), index=idx)

    for factory in (make_lstm, make_transformer):
        model = factory(seed=1, epochs=1, seq_len=5)
        model.fit(X, y)
        proba = model.predict_proba(X.iloc[:20])
        assert proba.shape == (20, 3)
        assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-4)
