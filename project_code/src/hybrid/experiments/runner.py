"""Walk-forward orchestration: train per fold, collect out-of-sample predictions, backtest.

This is the shared engine the experiment scripts call. It never lets a model see the
future: models are fit on each fold's train slice and predict only that fold's
(embargoed) test slice; the concatenated out-of-sample predictions are what we
evaluate. Nothing here is fit on the whole series.
"""
from __future__ import annotations

from typing import Callable

import pandas as pd

from ..backtest.baselines import buy_and_hold, from_proba
from ..backtest.engine import backtest_positions
from ..backtest.walkforward import concat_oos, walk_forward_folds
from ..config import ProjectConfig
from ..evaluation.returns import summarize
from ..features.merge import feature_columns
from ..hybrid.combiner import combine
from ..models.base import BaseDirectionalModel

ModelFactory = Callable[[int], BaseDirectionalModel]

# Curated, interpretable feature set for GP terminals (kept small so rules stay readable).
GP_FEATURE_CANDIDATES = [
    "rsi_14", "macd_hist_norm", "macd_diff_norm", "atr_pct", "close_to_sma_50",
    "close_to_ema_20", "bb_pctb", "adx_14", "di_diff", "ret_1", "vol_rel",
    "sent_vix", "sent_vix_z", "sent_fear_greed", "sent_maxdd_21", "sent_skew_21",
]


def gp_features(df: pd.DataFrame) -> list[str]:
    """Curated GP terminals that actually exist in this table (sentiment present in 'full')."""
    return [f for f in GP_FEATURE_CANDIDATES if f in df.columns]


# A feature is used in a fold only if at least this share of its TRAIN rows is observed.
# Without it, a series that starts late (CNN Fear & Greed: Feb 2021) is a constant
# placeholder in training but takes real values in the test slice, so a model or rule
# that "uses" it behaves arbitrarily out of sample.
MIN_TRAIN_COVERAGE = 0.5


def covered(train: pd.DataFrame, cols: list[str], min_cov: float = MIN_TRAIN_COVERAGE) -> list[str]:
    """Columns whose non-missing share in the training slice is at least ``min_cov``."""
    return [c for c in cols if train[c].notna().mean() >= min_cov]


def walk_forward_predict(
    df: pd.DataFrame,
    model_factory: ModelFactory,
    cfg: ProjectConfig,
    target: str = "label_short",
    feature_cols: list[str] | None = None,
) -> pd.Series:
    """Out-of-sample P(up) across all walk-forward folds, indexed by date."""
    fcols = feature_cols if feature_cols is not None else feature_columns(df)
    data = df.dropna(subset=[target])  # trims NaN-label head (early) and tail (forward)
    folds = walk_forward_folds(len(data), cfg.backtest.walkforward)
    pieces: list[pd.Series] = []
    for fold in folds:
        train, test = fold.slice(data)
        fc = covered(train, fcols)
        model = model_factory(cfg.repro.seed)
        model.fit(train[fc], train[target])
        pieces.append(pd.Series(model.prob_up(test[fc]), index=test.index))
    return concat_oos(pieces)


def evaluate_strategy(
    df: pd.DataFrame, prob_up: pd.Series, cfg: ProjectConfig, threshold: float = 0.5
) -> dict:
    """Backtest a P(up) signal on the OOS window; return metrics + the buy&hold benchmark."""
    close = df["px_close"].reindex(prob_up.index)
    signal = from_proba(prob_up, threshold)
    strat = backtest_positions(signal, close, cfg.backtest.costs)

    bh = backtest_positions(buy_and_hold(prob_up.index), close, cfg.backtest.costs)
    m = summarize(strat.net_returns, strat.equity)
    m["bh_sharpe"] = summarize(bh.net_returns, bh.equity)["sharpe"]
    m["bh_total_return"] = bh.total_return
    m["exposure"] = float((signal > 0).mean())
    return m


def _bt_metrics(df: pd.DataFrame, position: pd.Series, cfg: ProjectConfig) -> dict:
    close = df["px_close"].reindex(position.index)
    res = backtest_positions(position, close, cfg.backtest.costs)
    m = summarize(res.net_returns, res.equity)
    m["exposure"] = float((position > 0).mean())
    return m


def walk_forward_ml_gp(
    df: pd.DataFrame,
    model_factory: ModelFactory,
    cfg: ProjectConfig,
    target: str = "label_short",
    gp_feats: list[str] | None = None,
) -> tuple[pd.Series, pd.Series, list]:
    """Walk forward training BOTH an ML model and a GP rule per fold, on identical folds.

    Returns (ml_prob_oos, gp_signal_oos, rules). Each fold's GP rule is evolved on that
    fold's train slice only and applied to its embargoed test slice — same leakage
    discipline as the ML side. GP-per-fold is the expensive part; use modest gp settings.
    """
    from ..gp.evolve import evolve_rule  # local import: heavy (DEAP) + avoids cycle

    fcols = feature_columns(df)
    gfeats = gp_feats if gp_feats is not None else gp_features(df)
    data = df.dropna(subset=[target])
    folds = walk_forward_folds(len(data), cfg.backtest.walkforward)

    ml_pieces, gp_pieces, rules = [], [], []
    for fold in folds:
        train, test = fold.slice(data)
        fc = covered(train, fcols)
        gf = covered(train, gfeats)
        model = model_factory(cfg.repro.seed)
        model.fit(train[fc], train[target])
        ml_pieces.append(pd.Series(model.prob_up(test[fc]), index=test.index))

        rule, _ = evolve_rule(
            train[gf + ["px_close"]], train["px_close"], gf, cfg.gp, cfg.backtest.costs,
            seed=cfg.repro.seed,
        )
        gp_pieces.append(rule.signal(test))
        rules.append(rule)
    return concat_oos(ml_pieces), concat_oos(gp_pieces), rules


def evaluate_ml_gp_hybrid(
    df: pd.DataFrame, ml_prob: pd.Series, gp_signal: pd.Series, cfg: ProjectConfig,
    threshold: float = 0.5,
) -> dict[str, dict]:
    """Head-to-head: ML-only vs GP-only vs hybrid vs buy-and-hold on the same OOS window."""
    idx = ml_prob.index
    ml_pos = (ml_prob > threshold).astype("float64")
    gp_pos = (gp_signal.reindex(idx).fillna(0.0) > 0).astype("float64")
    hyb_pos = combine(ml_prob, gp_signal, cfg.hybrid, threshold)
    return {
        "ml_only": _bt_metrics(df, ml_pos, cfg),
        "gp_only": _bt_metrics(df, gp_pos, cfg),
        f"hybrid_{cfg.hybrid.mode}": _bt_metrics(df, hyb_pos, cfg),
        "buy_hold": _bt_metrics(df, buy_and_hold(idx), cfg),
    }
