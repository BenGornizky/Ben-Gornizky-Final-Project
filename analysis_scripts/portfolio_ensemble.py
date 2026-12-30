"""Alternative ML-GP combinations and a dynamic multi-stock portfolio, from a saved OOS store.

Combination modes (all fixed in advance, no fitting on test data):
  filter (AND)  : long if ML long and GP long (the hybrid of the main results)
  union (OR)    : long if ML long or GP long
  soft vote     : position 0, 0.5 or 1 = average of the ML and GP long signals
Dynamic portfolio (per seed, then averaged): each day, capital is split over the stocks whose
signal is long (equal weight, or inverse 63-day volatility weight, computed from past
returns only); the rest is cash. Benchmark: equal-weight buy-and-hold of the ten stocks,
rebalanced daily. Costs are charged on every change of weight.
Usage: portfolio_ensemble.py <run_dir>  (writes <run_dir>/portfolio.json)"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from hybrid.backtest.engine import backtest_positions
from hybrid.config import load_config
from hybrid.evaluation.returns import max_drawdown, sharpe

R = Path(sys.argv[1])
store = pickle.load(open(R / "oos_store.pkl", "rb"))
c = load_config().backtest.costs
cost = (c.commission_bps + c.slippage_bps) / 1e4
lag = c.execution_lag


def sigs(d):
    pr = d["proba"]
    ml = (pr["p_up"] > pr["p_down"]).astype(float)
    gp = (d["gp"].reindex(pr.index).fillna(0.0) > 0).astype(float)
    return {"ML": ml, "GP": gp, "Filter (AND)": ml * gp, "Union (OR)": np.maximum(ml, gp), "Soft vote": (ml + gp) / 2}


# ---- per-stock combination modes
per = {}
for (seed, tk), d in store.items():
    for k, pos in sigs(d).items():
        per.setdefault(k, []).append((seed, tk, sharpe(backtest_positions(pos, d["close"], c).net_returns), float(pos.mean())))
modes = {}
for k, v in per.items():
    t = pd.DataFrame(v, columns=["seed", "tk", "sh", "ex"]).groupby("tk").mean(numeric_only=True)
    modes[k] = {"sharpe": float(t.sh.mean()), "exposure": float(t.ex.mean()), "_per": t.sh}
for k in ("Filter (AND)", "Union (OR)", "Soft vote", "GP"):
    d = (modes[k]["_per"] - modes["ML"]["_per"]).to_numpy()
    modes[k]["vs_ML_diff"], modes[k]["vs_ML_p"], modes[k]["vs_ML_better_on"] = float(d.mean()), float(wilcoxon(d).pvalue), int((d > 0).sum())
for k in modes:
    modes[k].pop("_per")


# ---- dynamic portfolio
def port(weights, rets):
    w = weights.shift(lag).fillna(0.0)
    turn = w.diff().abs().sum(axis=1).fillna(w.abs().sum(axis=1))
    net = (w * rets).sum(axis=1) - cost * turn
    return net


out_p = {}
seeds = sorted({s for s, _ in store})
for seed in seeds:
    ds = {tk: d for (s, tk), d in store.items() if s == seed}
    close = pd.DataFrame({tk: d["close"] for tk, d in ds.items()}).dropna()
    rets = close.pct_change().shift(-1).fillna(0.0)  # return from t to t+1, earned by weight held at t
    vol = close.pct_change().rolling(63).std()
    for strat in ("ML", "GP", "Filter (AND)", "Union (OR)", "Soft vote", "Buy & hold"):
        if strat == "Buy & hold":
            sig = pd.DataFrame(1.0, index=close.index, columns=close.columns)
        else:
            sig = pd.DataFrame({tk: sigs(d)[strat] for tk, d in ds.items()}).reindex(close.index).fillna(0.0)
        for scheme in ("equal", "inverse_vol"):
            raw = sig if scheme == "equal" else sig / vol
            w = raw.div(len(close.columns)) if scheme == "equal" else raw.div((1 / vol).sum(axis=1), axis=0)
            w = w.fillna(0.0)
            net = port(w, rets).iloc[63:]
            eq = (1 + net).cumprod()
            r = out_p.setdefault(f"{strat} | {scheme}", {"sharpe": [], "cagr": [], "maxdd": [], "exposure": []})
            r["sharpe"].append(sharpe(net))
            r["cagr"].append(float(eq.iloc[-1] ** (252 / len(eq)) - 1))
            r["maxdd"].append(float(max_drawdown(eq)))
            r["exposure"].append(float(w.sum(axis=1).iloc[63:].mean()))
port_out = {k: {a: float(np.mean(b)) for a, b in v.items()} | {"sd_seeds": float(np.std(v["sharpe"], ddof=1))} for k, v in out_p.items()}
res = {"modes": modes, "portfolio": port_out, "seeds": seeds}
(R / "portfolio.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
