"""Evolve and display interpretable GP trading rules, per ticker, with OOS performance.

Uses a single expanding split (train early, test late) for a fast, readable demo; the
full walk-forward hybrid is exercised by the experiment runner (P7). Prints the evolved
rule verbatim — the interpretable artifact you show the committee.

    uv run python scripts/02_run_gp.py --quick
    uv run python scripts/02_run_gp.py --population 300 --generations 60 --seeds 5   # full
"""
from __future__ import annotations

import typer

from hybrid import paths
from hybrid.backtest.engine import backtest_positions
from hybrid.config import load_config, set_seeds
from hybrid.data import cache
from hybrid.evaluation.returns import summarize
from hybrid.experiments.runner import gp_features
from hybrid.gp.evolve import evolve_rule_multiseed


def main(
    quick: bool = False,
    population: int = 120,
    generations: int = 25,
    seeds: int = 3,
    test_frac: float = 0.3,
) -> None:
    cfg = load_config()
    set_seeds(cfg.repro.seed, cfg.repro.deterministic)
    gp_cfg = cfg.gp.model_copy(
        update={"population": population, "generations": generations, "n_seeds": seeds}
    )
    tickers = ["AAPL", "MSFT", "XOM"] if quick else cfg.data.tickers
    print(f"[gp] pop={population} gen={generations} seeds={seeds} | tickers={tickers}")

    for tk in tickers:
        path = paths.PROCESSED / "full" / f"{tk}.parquet"
        if not path.exists():
            print(f"  {tk}: missing {path.name}; run 01_build_features")
            continue
        df = cache.load_df(path).dropna(subset=["label_short"])
        gfeats = gp_features(df)
        split = int(len(df) * (1.0 - test_frac))
        train, test = df.iloc[:split], df.iloc[split:]

        rule, infos = evolve_rule_multiseed(
            train[gfeats + ["px_close"]], train["px_close"], gfeats, gp_cfg,
            cfg.backtest.costs, base_seed=cfg.repro.seed,
        )
        sig = rule.signal(test)
        res = backtest_positions(sig, test["px_close"], cfg.backtest.costs)
        m = summarize(res.net_returns, res.equity)
        fits = [round(i["train_fitness"], 2) for i in infos]
        print(f"\n=== {tk} ===")
        print(f"  RULE: {rule.expr}")
        print(f"  size={rule.size} depth={rule.depth} | train fitness/seed={fits}")
        print(f"  OOS: Sharpe={m['sharpe']:.2f}  total_ret={m['total_return']:.1%}  "
              f"maxDD={m['max_drawdown']:.1%}  exposure={float((sig > 0).mean()):.0%}  n={m['n_bars']}")


if __name__ == "__main__":
    typer.run(main)
