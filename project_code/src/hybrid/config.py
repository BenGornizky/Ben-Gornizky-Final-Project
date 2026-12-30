"""Typed, validated configuration for the whole pipeline.

Every knob lives in a ``configs/*.yaml`` file and is validated here with pydantic,
so a typo or an out-of-range value fails loudly at load time rather than silently
corrupting an experiment. ``load_config()`` assembles the sections into one
``ProjectConfig``.

Section -> file mapping:
    repro     -> configs/base.yaml
    data      -> configs/data.yaml
    sentiment -> configs/sentiment.yaml
    features  -> configs/features.yaml
    labeling  -> configs/labeling.yaml
    backtest  -> configs/backtest.yaml
    gp        -> configs/gp.yaml
    hybrid    -> configs/hybrid.yaml
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from . import paths


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
class ReproConfig(BaseModel):
    """Global reproducibility settings."""

    seed: int = 42
    deterministic: bool = True


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
class DataConfig(BaseModel):
    """What to download and over what window."""

    start: str = "2013-01-01"
    end: str = "2023-12-31"
    # sector -> list of tickers (the study universe)
    sectors: dict[str, list[str]] = Field(
        default_factory=lambda: {
            "Technology": ["AAPL", "MSFT", "NVDA", "GOOGL"],
            "Energy": ["XOM", "CVX", "COP"],
            "Healthcare": ["JNJ", "PFE", "UNH"],
        }
    )
    # sector ETFs + market benchmark used for baselines / regime labelling
    benchmarks: list[str] = Field(default_factory=lambda: ["SPY", "XLK", "XLE", "XLV"])
    vix_ticker: str = "^VIX"
    price_source: Literal["yfinance"] = "yfinance"

    @property
    def tickers(self) -> list[str]:
        """Flat, de-duplicated list of all study tickers (excludes benchmarks/VIX)."""
        seen: list[str] = []
        for names in self.sectors.values():
            for t in names:
                if t not in seen:
                    seen.append(t)
        return seen

    def sector_of(self, ticker: str) -> str | None:
        for sector, names in self.sectors.items():
            if ticker in names:
                return sector
        return None


# --------------------------------------------------------------------------- #
# Sentiment / psychological signals
# --------------------------------------------------------------------------- #
class SentimentSourceConfig(BaseModel):
    """One pluggable psychological-signal source.

    ``tier`` documents data reliability/horizon (see docs/learning/02):
    A = long-horizon & reliable (VIX, put/call, Fear&Greed, behavioral stats),
    B = fragile/optional (Google Trends), C = NLP demonstration (FinBERT/VADER).
    """

    name: str
    tier: Literal["A", "B", "C"]
    enabled: bool = True
    params: dict[str, Any] = Field(default_factory=dict)


class SentimentConfig(BaseModel):
    sources: list[SentimentSourceConfig] = Field(default_factory=list)

    def enabled_sources(self, tiers: tuple[str, ...] | None = None) -> list[SentimentSourceConfig]:
        out = [s for s in self.sources if s.enabled]
        if tiers is not None:
            out = [s for s in out if s.tier in tiers]
        return out


# --------------------------------------------------------------------------- #
# Feature engineering
# --------------------------------------------------------------------------- #
class FeaturesConfig(BaseModel):
    """Technical-indicator params plus the lag/rolling structure applied to all features."""

    # indicator name -> kwargs passed to the indicator function
    indicators: dict[str, dict[str, Any]] = Field(
        default_factory=lambda: {
            "rsi": {"length": 14},
            "macd": {"fast": 12, "slow": 26, "signal": 9},
            "atr": {"length": 14},
            "sma": {"length": 50},
            "ema": {"length": 20},
            "bbands": {"length": 20, "std": 2.0},
            "adx": {"length": 14},
        }
    )
    lags: list[int] = Field(default_factory=lambda: [1, 2, 3, 5])
    rolling_windows: list[int] = Field(default_factory=lambda: [5, 10, 21])


# --------------------------------------------------------------------------- #
# Labeling
# --------------------------------------------------------------------------- #
class LabelingConfig(BaseModel):
    """Prediction targets: directional (up/down/neutral) + continuous return.

    The neutral band ``theta`` is volatility-scaled by default: theta = k * sigma_h,
    where sigma_h is the rolling std of h-day forward returns. This keeps class
    balance sane across low- and high-volatility regimes.
    """

    horizon_short: int = 5
    horizon_medium: int = 21
    band_method: Literal["vol_scaled", "fixed"] = "vol_scaled"
    neutral_band_k: float = 0.5  # used when band_method == "vol_scaled"
    fixed_band: float = 0.01  # used when band_method == "fixed"
    vol_window: int = 63  # trading days for sigma estimation

    @property
    def horizons(self) -> dict[str, int]:
        return {"short": self.horizon_short, "medium": self.horizon_medium}


# --------------------------------------------------------------------------- #
# Backtest (costs + walk-forward)
# --------------------------------------------------------------------------- #
class CostsConfig(BaseModel):
    commission_bps: float = 5.0  # per side, basis points
    slippage_bps: float = 5.0
    execution_lag: int = 1  # decide at close t, execute at t+lag


class WalkForwardConfig(BaseModel):
    scheme: Literal["expanding", "rolling"] = "expanding"
    train_min: int = 756  # ~3 trading years minimum train
    test_size: int = 126  # ~6 months per test fold
    step: int = 126
    embargo: int = 21  # gap between train and test; must be >= max horizon

    @model_validator(mode="after")
    def _check(self) -> "WalkForwardConfig":
        if self.embargo < 0:
            raise ValueError("embargo must be >= 0")
        if self.test_size <= 0 or self.train_min <= 0:
            raise ValueError("train_min and test_size must be positive")
        return self


class BacktestConfig(BaseModel):
    costs: CostsConfig = Field(default_factory=CostsConfig)
    walkforward: WalkForwardConfig = Field(default_factory=WalkForwardConfig)
    initial_capital: float = 100_000.0
    allow_short: bool = False


# --------------------------------------------------------------------------- #
# Genetic Programming
# --------------------------------------------------------------------------- #
class GPConfig(BaseModel):
    population: int = 400
    generations: int = 60
    max_depth: int = 6  # hard bloat cap (staticLimit)
    parsimony_coef: float = 1e-3  # penalty per node in scalar fitness
    fitness_metric: Literal["sharpe", "sortino"] = "sharpe"
    multiobjective: bool = False  # True -> NSGA-II Pareto (Sharpe vs size)
    n_seeds: int = 5
    tournament_size: int = 7
    crossover_prob: float = 0.8
    mutation_prob: float = 0.15

    @field_validator("crossover_prob", "mutation_prob")
    @classmethod
    def _prob(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("probabilities must be in [0, 1]")
        return v


# --------------------------------------------------------------------------- #
# Hybrid combiner
# --------------------------------------------------------------------------- #
class HybridConfig(BaseModel):
    """How GP rules combine with ML predictions.

    filter   : take the ML trade only when the GP boolean rule also agrees (most interpretable)
    feature  : feed the GP signal as an extra ML input (stacking)
    ensemble : convex blend of ML probability and GP signal
    """

    mode: Literal["filter", "feature", "ensemble"] = "filter"
    ensemble_weight: float = 0.5  # weight on ML in ensemble mode

    @field_validator("ensemble_weight")
    @classmethod
    def _w(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("ensemble_weight must be in [0, 1]")
        return v


# --------------------------------------------------------------------------- #
# Top-level
# --------------------------------------------------------------------------- #
class ProjectConfig(BaseModel):
    repro: ReproConfig = Field(default_factory=ReproConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    sentiment: SentimentConfig = Field(default_factory=SentimentConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    labeling: LabelingConfig = Field(default_factory=LabelingConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)
    gp: GPConfig = Field(default_factory=GPConfig)
    hybrid: HybridConfig = Field(default_factory=HybridConfig)

    @model_validator(mode="after")
    def _embargo_covers_horizon(self) -> "ProjectConfig":
        max_h = max(self.labeling.horizon_short, self.labeling.horizon_medium)
        if self.backtest.walkforward.embargo < max_h:
            raise ValueError(
                f"walk-forward embargo ({self.backtest.walkforward.embargo}) must be "
                f">= max prediction horizon ({max_h}) to prevent label leakage across folds"
            )
        return self


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
_SECTION_FILES = {
    "repro": "base.yaml",
    "data": "data.yaml",
    "sentiment": "sentiment.yaml",
    "features": "features.yaml",
    "labeling": "labeling.yaml",
    "backtest": "backtest.yaml",
    "gp": "gp.yaml",
    "hybrid": "hybrid.yaml",
}


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data or {}


def load_config(config_dir: str | Path | None = None) -> ProjectConfig:
    """Assemble a validated ``ProjectConfig`` from ``configs/*.yaml``.

    Missing files fall back to schema defaults, so a partial config is valid.
    """
    cfg_dir = Path(config_dir) if config_dir is not None else paths.CONFIGS
    sections: dict[str, Any] = {}
    for section, filename in _SECTION_FILES.items():
        sections[section] = _read_yaml(cfg_dir / filename)
    return ProjectConfig(**sections)


def load_model_config(name: str, config_dir: str | Path | None = None) -> dict[str, Any]:
    """Load a per-model hyperparameter file, e.g. configs/models/gbm.yaml."""
    cfg_dir = Path(config_dir) if config_dir is not None else paths.CONFIGS
    return _read_yaml(cfg_dir / "models" / f"{name}.yaml")


def set_seeds(seed: int, deterministic: bool = True) -> None:
    """Seed all RNGs we can reach. Torch is seeded lazily only if installed."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover
        pass
    import os

    os.environ["PYTHONHASHSEED"] = str(seed)
    try:  # torch is an optional (deep) dependency
        import torch

        torch.manual_seed(seed)
        if deterministic:
            torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass
