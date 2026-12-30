"""Run the ablation experiment: does the sentiment layer help, net of costs?

For each variant (full vs nosent) and ticker, walk-forward-train the model, collect
out-of-sample P(up), backtest with costs, and report Sharpe/return vs buy-and-hold.

    uv run python scripts/03_run_experiment.py --quick
    uv run python scripts/03_run_experiment.py --model rf --target label_medium
"""
from __future__ import annotations

import typer

from hybrid import paths
from hybrid.config import load_config, set_seeds
from hybrid.data import cache
from hybrid.experiments.runner import evaluate_strategy, walk_forward_predict
from hybrid.models.gbm import make_gbm
from hybrid.models.rf import make_rf

_FACTORIES = {"gbm": make_gbm, "rf": make_rf}


def main(
    quick: bool = False, model: str = "gbm", target: str = "label_short", trees: int = 0
) -> None:
    cfg = load_config()
    set_seeds(cfg.repro.seed, cfg.repro.deterministic)
    base_factory = _FACTORIES[model]
    # `trees` overrides estimator count for a faster preliminary run (0 = model default)
    make_model = (
        (lambda seed: base_factory(seed=seed, n_estimators=trees)) if trees > 0 else base_factory
    )
    tickers = ["AAPL", "MSFT"] if quick else cfg.data.tickers

    print(f"[experiment] ablation | model={model} target={target} tickers={tickers}")
    print(f"{'variant':7s} {'ticker':6s} {'sharpe':>7s} {'bh_shrp':>7s} "
          f"{'tot_ret':>8s} {'bh_ret':>8s} {'maxDD':>7s} {'expo':>5s} {'n':>5s}")
    summary: dict[str, list[float]] = {"full": [], "nosent": []}
    for variant in ("full", "nosent"):
        for tk in tickers:
            path = paths.PROCESSED / variant / f"{tk}.parquet"
            if not path.exists():
                print(f"  {variant:7s} {tk:6s}  (missing {path.name}; run 01_build_features)")
                continue
            df = cache.load_df(path)
            prob_up = walk_forward_predict(df, lambda s: make_model(seed=s), cfg, target=target)
            if prob_up.empty:
                print(f"  {variant:7s} {tk:6s}  (no OOS predictions — data too short for walk-forward)")
                continue
            m = evaluate_strategy(df, prob_up, cfg)
            summary[variant].append(m["sharpe"])
            print(f"{variant:7s} {tk:6s} {m['sharpe']:7.2f} {m['bh_sharpe']:7.2f} "
                  f"{m['total_return']:8.1%} {m['bh_total_return']:8.1%} "
                  f"{m['max_drawdown']:7.1%} {m['exposure']:5.0%} {m['n_bars']:5d}")

    print("-" * 60)
    for variant, sharpes in summary.items():
        if sharpes:
            print(f"  mean {variant:7s} strategy Sharpe = {sum(sharpes)/len(sharpes):+.2f}")
    if summary["full"] and summary["nosent"]:
        d = sum(summary["full"]) / len(summary["full"]) - sum(summary["nosent"]) / len(summary["nosent"])
        print(f"  sentiment effect (full - nosent) on mean Sharpe = {d:+.2f}")


if __name__ == "__main__":
    typer.run(main)
