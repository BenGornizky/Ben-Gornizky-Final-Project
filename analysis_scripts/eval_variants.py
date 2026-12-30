"""Offline evaluation of decision-rule and execution-lag variants from saved OOS outputs."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from hybrid.backtest.baselines import buy_and_hold
from hybrid.backtest.engine import backtest_positions
from hybrid.config import load_config
from hybrid.evaluation.returns import summarize

R = Path(sys.argv[1])
store = pickle.load(open(R / "oos_store.pkl", "rb"))
costs0 = load_config().backtest.costs
rng = np.random.default_rng(0)

def positions(d):
    pr = d["proba"]
    gp = (d["gp"].reindex(pr.index).fillna(0.0) > 0)
    ml0 = pr["p_up"] > 0.5
    ml1 = pr["p_up"] > pr["p_down"]
    f = lambda x: x.astype("float64")
    return {"ML (P_up>0.5) [original]": f(ml0), "ML (P_up>P_down)": f(ml1), "GP": f(gp),
            "Hybrid (P_up>0.5 & GP) [original]": f(ml0 & gp), "Hybrid (P_up>P_down & GP)": f(ml1 & gp),
            "Buy & hold": buy_and_hold(pr.index)}

res = {}
for lag in (1, 2):
    costs = costs0.model_copy(update={"execution_lag": lag})
    rows = {}
    for (seed, tk), d in store.items():
        for name, pos in positions(d).items():
            r = backtest_positions(pos, d["close"], costs)
            m = summarize(r.net_returns, r.equity)
            m["exposure"] = float((pos > 0).mean())
            rows.setdefault(name, []).append((seed, tk, m))
    res[lag] = rows

def table(lag):
    out = {}
    for name, items in res[lag].items():
        seeds = sorted({s for s, _, _ in items})
        per_seed = [np.mean([m["sharpe"] for s2, _, m in items if s2 == s]) for s in seeds]
        out[name] = {"sharpe": float(np.mean(per_seed)), "sd_seeds": float(np.std(per_seed, ddof=1)) if len(seeds) > 1 else 0.0,
                     "sortino": float(np.mean([m["sortino"] for _, _, m in items])),
                     "maxdd": float(np.mean([m["max_drawdown"] for _, _, m in items])),
                     "cagr": float(np.mean([m["cagr"] for _, _, m in items])),
                     "exposure": float(np.mean([m["exposure"] for _, _, m in items]))}
    return out

def per_ticker(lag, name):
    tks = sorted({t for _, t, _ in res[lag][name]})
    return np.array([np.mean([m["sharpe"] for _, t2, m in res[lag][name] if t2 == t]) for t in tks]), tks

def test(lag, a, b):
    da, tks = per_ticker(lag, a); db, _ = per_ticker(lag, b)
    d = da - db
    bs = [rng.choice(d, len(d), replace=True).mean() for _ in range(10000)]
    try: p = float(wilcoxon(d).pvalue)
    except ValueError: p = float("nan")
    return {"mean_diff": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "wilcoxon_p": p, "a_better": int((d > 0).sum()), "n": len(d)}

pairs = [("ML (P_up>P_down)", "ML (P_up>0.5) [original]"), ("GP", "ML (P_up>P_down)"),
         ("Hybrid (P_up>P_down & GP)", "ML (P_up>P_down)"), ("ML (P_up>P_down)", "Buy & hold"),
         ("GP", "Buy & hold"), ("Hybrid (P_up>P_down & GP)", "Buy & hold"), ("GP", "ML (P_up>0.5) [original]")]
out = {"seeds": sorted({s for s, _ in store}), "tickers": sorted({t for _, t in store}),
       "lag1": table(1), "lag2": table(2),
       "tests_lag1": {f"{a} vs {b}": test(1, a, b) for a, b in pairs},
       "tests_lag2": {f"{a} vs {b}": test(2, a, b) for a, b in pairs}}
# per-ticker table (lag1, improved variants)
out["per_ticker_lag1"] = {}
for name in res[1]:
    v, tks = per_ticker(1, name)
    out["per_ticker_lag1"][name] = dict(zip(tks, map(float, v)))
(R / "variants.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
for lag in ("lag1", "lag2"):
    print(lag)
    for n, v in out[lag].items():
        print(f"  {n:38s} sharpe={v['sharpe']:.2f} (sd {v['sd_seeds']:.2f}) maxdd={v['maxdd']:.2f} exp={v['exposure']:.2f} cagr={v['cagr']:.3f}")
print("TESTS lag1")
for k, v in out["tests_lag1"].items():
    print(f"  {k}: diff={v['mean_diff']:.2f} ci={v['ci95'][0]:.2f}..{v['ci95'][1]:.2f} p={v['wilcoxon_p']:.3f} better {v['a_better']}/{v['n']}")
