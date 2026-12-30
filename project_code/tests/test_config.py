"""P0 smoke tests: the config contracts load, validate, and reject bad input."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from hybrid.config import (
    ProjectConfig,
    WalkForwardConfig,
    load_config,
    set_seeds,
)
from hybrid.sentiment.base import MARKET, SentimentSource


def test_load_config_defaults_and_files():
    cfg = load_config()
    assert isinstance(cfg, ProjectConfig)
    # tickers flattened & de-duplicated across sectors
    assert "AAPL" in cfg.data.tickers
    assert len(cfg.data.tickers) == len(set(cfg.data.tickers))
    assert cfg.data.sector_of("AAPL") == "Technology"
    assert cfg.data.sector_of("NOPE") is None
    assert cfg.labeling.horizons == {"short": 5, "medium": 21}


def test_enabled_sentiment_tier_filter():
    cfg = load_config()
    tier_a = {s.name for s in cfg.sentiment.enabled_sources(("A",))}
    assert {"vix", "fear_greed"}.issubset(tier_a)
    # disabled Tier-C sources are excluded
    assert "finbert" not in {s.name for s in cfg.sentiment.enabled_sources()}


def test_embargo_must_cover_horizon():
    # embargo (10) < medium horizon (21) -> must raise at model validation
    with pytest.raises(ValidationError):
        ProjectConfig(
            labeling={"horizon_short": 5, "horizon_medium": 21},
            backtest={"walkforward": {"embargo": 10}},
        )


def test_walkforward_rejects_nonpositive():
    with pytest.raises(ValidationError):
        WalkForwardConfig(test_size=0)


def test_set_seeds_is_deterministic():
    set_seeds(123)
    a = np.random.rand(5)
    set_seeds(123)
    b = np.random.rand(5)
    assert np.allclose(a, b)


def test_sentiment_validate_enforces_schema():
    good = pd.DataFrame(
        {"date": ["2020-01-02"], "ticker": [MARKET], "signal": ["vix"], "value": [22.5]}
    )
    out = SentimentSource.validate(good)
    assert list(out.columns) == ["date", "ticker", "signal", "value"]
    assert out["date"].dtype.kind == "M"

    bad = pd.DataFrame({"date": ["2020-01-02"], "value": [1.0]})  # missing ticker/signal
    with pytest.raises(ValueError):
        SentimentSource.validate(bad)
