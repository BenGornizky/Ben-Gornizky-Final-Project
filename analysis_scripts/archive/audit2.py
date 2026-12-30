"""Read-only audit checks #2: timing placebo, Fear&Greed fold coverage, determinism of the pipeline."""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from hybrid import paths
from hybrid.backtest.baselines import buy_and_hold
from hybrid.backtest.engine import backtest_positions
from hybrid.backtest.walkforward import walk_forward_folds
from hybrid.config import load_config, set_seeds
from hybrid.data import cache
from hybrid.evaluation.returns import sharpe
from hybrid.experiments.runner import evaluate_ml_gp_hybrid, walk_forward_ml_gp
from hybrid.models.gbm import make_gbm

S = Path(r"C:\Users\BENGOR~1\AppData\Local\Temp\claude\a11295f731569a07\49e23b55-4e28-4bab-9a72-d2d08958a76c\scratchpad")
store = pickle.load(open(S / "results2" / "oos_store.pkl", "rb"))
costs = load_config().backtest.costs
rng = np.random.default_rng(0)

# ---- A. timing placebo: circularly shift each strategy's position series vs. returns
def strat_positions(d):
    pr = d["proba"]; gp = (d["gp"].reindex(pr.index).fillna(0.0) > 0)
    ml = pr["p_up"] > pr["p_down"]
    return {"ML corrected": ml.astype(float), "GP": gp.astype(float), "Hybrid corrected": (ml & gp).astype(float)}

res = {k: {"actual": [], "placebo_mean": [], "pctile": []} for k in ("ML corrected", "GP", "Hybrid corrected")}
for (seed, tk), d in store.items():
    close = d["close"]; n = len(close)
    for name, pos in strat_positions(d).items():
        act = sharpe(backtest_positions(pos, close, costs).net_returns)
        vals = []
        for _ in range(200):
            k = int(rng.integers(21, n - 21))
            sh = pd.Series(np.roll(pos.to_numpy(), k), index=pos.index)
            vals.append(sharpe(backtest_positions(sh, close, costs).net_returns))
        vals = np.array(vals)
        res[name]["actual"].append(act); res[name]["placebo_mean"].append(vals.mean())
        res[name]["pctile"].append(float((vals < act).mean()))
print("A. TIMING PLACEBO (all seeds x stocks):")
for name, r in res.items():
    a, p, q = np.array(r["actual"]), np.array(r["placebo_mean"]), np.array(r["pctile"])
    print(f"  {name:17s} actual mean Sharpe={a.mean():.2f}  placebo mean={p.mean():.2f}  "
          f"mean percentile of actual={q.mean():.2f}  share >95th pct={np.mean(q > 0.95):.2f}  n={len(a)}")

# ---- B. Fear & Greed availability per walk-forward fold (test_size=252 as used in reports)
cfg = load_config()
wf = cfg.backtest.walkforward.model_copy(update={"test_size": 252, "step": 252})
df = cache.load_df(paths.PROCESSED / "full" / "AAPL.parquet")
data = df.dropna(subset=["label_short"])
print("B. FEAR&GREED COVERAGE PER FOLD (AAPL):")
for i, f in enumerate(walk_forward_folds(len(data), wf)):
    tr, te = f.slice(data)
    a = tr["sent_fear_greed"].notna().mean(); b = te["sent_fear_greed"].notna().mean()
    print(f"  fold {i}: test {te.index.min().date()}..{te.index.max().date()}  F&G non-NaN in train={a:.2f}  in test={b:.2f}")

# ---- C. determinism: re-run original runner on AAPL (seed 42, fast config) and compare to earlier rerun
set_seeds(42, True)
c = cfg.model_copy(deep=True)
c.gp = c.gp.model_copy(update={"population": 60, "generations": 15, "n_seeds": 1})
c.backtest = c.backtest.model_copy(update={"walkforward": wf})
ml_prob, gp_sig, rules = walk_forward_ml_gp(df, lambda s: make_gbm(seed=s), c, "label_short")
m = evaluate_ml_gp_hybrid(df, ml_prob, gp_sig, c)
print("C. DETERMINISM AAPL seed42 now: ml=%.3f gp=%.3f hybrid=%.3f bh=%.3f" % (
    m["ml_only"]["sharpe"], m["gp_only"]["sharpe"], m["hybrid_filter"]["sharpe"], m["buy_hold"]["sharpe"]))
prev = json.loads((S / "handover" / "hybrid-trend-prediction" / "outputs" / "full_matrix.json").read_text(encoding="utf-8"))["AAPL"]["sharpe"]
fr = json.loads((S / "handover" / "full_matrix_friend.json").read_text(encoding="utf-8"))["AAPL"]["sharpe"]
print("   earlier rerun (my first):", prev)
print("   friend's file          :", fr)
