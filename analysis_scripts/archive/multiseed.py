"""Multi-seed ML vs GP vs Hybrid vs Buy&Hold run (progress-report experiment).

Writes results/multiseed.json (metrics) and results/returns.pkl (daily net returns for
paired bootstrap tests). Uses the handover package's own functions unchanged.
"""
import json
import pickle
import sys
import time
from pathlib import Path

from hybrid import paths
from hybrid.backtest.baselines import buy_and_hold
from hybrid.backtest.engine import backtest_positions
from hybrid.config import load_config, set_seeds
from hybrid.data import cache
from hybrid.evaluation.returns import summarize
from hybrid.experiments.runner import walk_forward_ml_gp
from hybrid.hybrid.combiner import combine
from hybrid.models.gbm import make_gbm

OUT = Path(sys.argv[1])
SEEDS = [int(s) for s in sys.argv[2].split(",")]
OUT.mkdir(parents=True, exist_ok=True)

base = load_config()
base.gp = base.gp.model_copy(update={"population": 60, "generations": 15, "n_seeds": 1})
wf = base.backtest.walkforward.model_copy(update={"test_size": 252, "step": 252})
base.backtest = base.backtest.model_copy(update={"walkforward": wf})

metrics, rets = {}, {}
t0 = time.time()
for seed in SEEDS:
    cfg = base.model_copy(deep=True)
    cfg.repro = cfg.repro.model_copy(update={"seed": seed})
    set_seeds(seed, cfg.repro.deterministic)
    for tk in cfg.data.tickers:
        df = cache.load_df(paths.PROCESSED / "full" / f"{tk}.parquet")
        ml_prob, gp_sig, rules = walk_forward_ml_gp(df, lambda s: make_gbm(seed=s), cfg, "label_short")
        if ml_prob.empty:
            continue
        idx = ml_prob.index
        close = df["px_close"].reindex(idx)
        pos = {
            "ml": (ml_prob > 0.5).astype("float64"),
            "gp": (gp_sig.reindex(idx).fillna(0.0) > 0).astype("float64"),
            "hybrid": combine(ml_prob, gp_sig, cfg.hybrid, 0.5),
            "bh": buy_and_hold(idx),
        }
        for name, p in pos.items():
            res = backtest_positions(p, close, cfg.backtest.costs)
            m = summarize(res.net_returns, res.equity)
            m["exposure"] = float((p > 0).mean())
            metrics.setdefault(str(seed), {}).setdefault(tk, {})[name] = m
            rets[(seed, tk, name)] = res.net_returns
        metrics[str(seed)][tk]["gp_depth"] = sum(r.depth for r in rules) / len(rules)
        metrics[str(seed)][tk]["gp_rules"] = [r.expr for r in rules]
        print(f"seed={seed} {tk} done  t={time.time()-t0:.0f}s", flush=True)
    (OUT / "multiseed.json").write_text(json.dumps(metrics, indent=1, default=str), encoding="utf-8")
    with open(OUT / "returns.pkl", "wb") as f:
        pickle.dump(rets, f)
print("ALL DONE", flush=True)
