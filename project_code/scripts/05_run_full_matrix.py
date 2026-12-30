"""Full experiment matrix: ML-only vs GP-only vs hybrid vs buy&hold, per ticker,
plus per-regime breakdown of the hybrid and a cup-and-handle event study.

GP-per-fold is the expensive part, so this uses a coarser walk-forward + modest GP by
default (`--fast`); drop it for the full-resolution final run. Writes a machine-readable
summary to outputs/full_matrix.json and prints a table.

    uv run python scripts/05_run_full_matrix.py --fast
"""
from __future__ import annotations

import json

import typer

from hybrid import paths
from hybrid.backtest.engine import backtest_positions
from hybrid.config import load_config, set_seeds
from hybrid.data import cache
from hybrid.evaluation.patterns import detect_cup_and_handle, event_study
from hybrid.evaluation.regimes import label_regimes
from hybrid.evaluation.returns import sharpe
from hybrid.experiments.runner import evaluate_ml_gp_hybrid, walk_forward_ml_gp
from hybrid.hybrid.combiner import combine
from hybrid.models.gbm import make_gbm


def main(fast: bool = True, gp_pop: int = 60, gp_gen: int = 15, tickers: str = "") -> None:
    cfg = load_config()
    set_seeds(cfg.repro.seed, cfg.repro.deterministic)
    cfg.gp = cfg.gp.model_copy(update={"population": gp_pop, "generations": gp_gen, "n_seeds": 1})
    if fast:  # coarser walk-forward -> fewer (heavier) GP evolutions
        wf = cfg.backtest.walkforward.model_copy(update={"test_size": 252, "step": 252})
        cfg.backtest = cfg.backtest.model_copy(update={"walkforward": wf})

    tks = [t.strip() for t in tickers.split(",") if t.strip()] or cfg.data.tickers
    regime = label_regimes(cache.load_df(paths.RAW / "prices" / "SPY.parquet")["close"])
    paths.ensure_dirs()

    print(f"[matrix] fast={fast} gp=({gp_pop}x{gp_gen}) tickers={tks}")
    header = f"{'ticker':6s} {'ml':>6s} {'gp':>6s} {'hybrid':>7s} {'b&h':>6s} {'bull':>6s} {'bear':>6s} {'ch_ev':>5s}"
    print(header)
    results: dict[str, dict] = {}
    for tk in tks:
        path = paths.PROCESSED / "full" / f"{tk}.parquet"
        if not path.exists():
            continue
        df = cache.load_df(path)
        ml_prob, gp_sig, rules = walk_forward_ml_gp(df, lambda s: make_gbm(seed=s), cfg, "label_short")
        if ml_prob.empty:
            print(f"{tk:6s}  (walk-forward produced no OOS predictions)")
            continue
        m = evaluate_ml_gp_hybrid(df, ml_prob, gp_sig, cfg)
        hyb_key = f"hybrid_{cfg.hybrid.mode}"

        # per-regime Sharpe of the hybrid strategy
        hyb_pos = combine(ml_prob, gp_sig, cfg.hybrid)
        res = backtest_positions(hyb_pos, df["px_close"].reindex(ml_prob.index), cfg.backtest.costs)
        reg = regime.reindex(res.net_returns.index)
        per_regime = {r: round(sharpe(res.net_returns[reg == r]), 3)
                      for r in ("bull", "bear", "sideways") if (reg == r).any()}

        # cup-and-handle event study on the full price history
        px = df["px_close"].dropna()
        ch = event_study(px, detect_cup_and_handle(px), horizon=10)
        avg_depth = sum(r.depth for r in rules) / len(rules)

        results[tk] = {
            "sharpe": {k: round(m[k]["sharpe"], 3) for k in ("ml_only", "gp_only", hyb_key, "buy_hold")},
            "per_regime_hybrid": per_regime,
            "avg_gp_depth": round(avg_depth, 2),
            "example_rule": rules[-1].expr,
            "cup_handle": {"n_events": ch.get("n_events", 0), "p_value": ch.get("p_value")},
        }
        s = results[tk]["sharpe"]
        print(f"{tk:6s} {s['ml_only']:6.2f} {s['gp_only']:6.2f} {s[hyb_key]:7.2f} {s['buy_hold']:6.2f} "
              f"{per_regime.get('bull', float('nan')):6.2f} {per_regime.get('bear', float('nan')):6.2f} "
              f"{ch.get('n_events', 0):5d}")

    out = paths.OUTPUTS / "full_matrix.json"
    out.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    # aggregate means
    def _mean(key):
        vals = [r["sharpe"][key] for r in results.values()]
        return sum(vals) / len(vals) if vals else float("nan")
    hyb_key = f"hybrid_{cfg.hybrid.mode}"
    print("-" * 60)
    print(f"  mean Sharpe  ml={_mean('ml_only'):.2f}  gp={_mean('gp_only'):.2f}  "
          f"{hyb_key}={_mean(hyb_key):.2f}  b&h={_mean('buy_hold'):.2f}")
    print(f"[matrix] wrote {out}")


if __name__ == "__main__":
    typer.run(main)
