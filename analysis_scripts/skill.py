"""Predictive-skill checks from saved OOS outputs -> skill.json.

A. Timing placebo: circularly shift each strategy's position series against returns
   (keeps exposure and turnover, destroys timing). 200 shifts per stock and seed.
B. Exposure- and turnover-matched random baseline: random long/flat series with the same
   mean holding periods in and out of the market (200 draws per stock and seed).
C. Classifier skill: corr(P_up - P_down, forward 5-day return), 3-class accuracy vs the
   majority-class share in the same OOS window, and AUC for "Up vs not Up".
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

from hybrid import paths
from hybrid.backtest.engine import backtest_positions
from hybrid.config import load_config
from hybrid.data import cache
from hybrid.evaluation.returns import sharpe

R = Path(sys.argv[1])
MODES = sys.argv[2] if len(sys.argv) > 2 else "main"
OUTNAME = "skill.json" if MODES == "main" else "skill_combos.json"
store = pickle.load(open(R / "oos_store.pkl", "rb"))
costs = load_config().backtest.costs
rng = np.random.default_rng(0)
N = 200


def strat_positions(d):
    pr = d["proba"]
    gp = d["gp"].reindex(pr.index).fillna(0.0) > 0
    ml = pr["p_up"] > pr["p_down"]
    f = lambda x: x.astype("float64")
    out = {"ML (P_up>P_down)": f(ml), "GP": f(gp), "Hybrid (P_up>P_down & GP)": f(ml & gp)}
    if MODES == "combos":
        out = {"Union (OR)": f(ml | gp), "Soft vote": (f(ml) + f(gp)) / 2}
    return out


def markov_like(arr, n):
    """Random long/flat series with the same mean holding period in and out of the market
    as ``arr`` (two-state Markov chain), hence about the same exposure and turnover."""
    a = arr.astype(bool)
    ch = np.flatnonzero(a[1:] != a[:-1]) + 1
    runs = np.diff(np.r_[0, ch, n])
    vals = a[np.r_[0, ch]]
    l1 = runs[vals].mean() if vals.any() else n
    l0 = runs[~vals].mean() if (~vals).any() else n
    p10, p01 = 1.0 / max(l1, 1.0), 1.0 / max(l0, 1.0)
    out = np.empty(n)
    s = rng.random() < (l1 / (l1 + l0))
    u = rng.random(n)
    for i in range(n):
        out[i] = s
        s = (u[i] >= p10) if s else (u[i] < p01)
    return out


def sh(pos, close):
    return sharpe(backtest_positions(pos, close, costs).net_returns)


placebo = {}
for (seed, tk), d in store.items():
    close = d["close"]
    n = len(close)
    for name, pos in strat_positions(d).items():
        act = sh(pos, close)
        arr = pos.to_numpy()
        shifts = np.array([sh(pd.Series(np.roll(arr, int(rng.integers(21, n - 21))), index=pos.index), close)
                           for _ in range(N)])
        rnd = np.array([sh(pd.Series(markov_like(arr, n), index=pos.index), close) for _ in range(N)])
        r = placebo.setdefault(name, {"tk": [], "actual": [], "shift_mean": [], "shift_pct": [], "random_mean": [], "random_pct": []})
        r["tk"].append(tk)
        r["actual"].append(act)
        r["shift_mean"].append(shifts.mean())
        r["shift_pct"].append(float((shifts < act).mean()))
        r["random_mean"].append(rnd.mean())
        r["random_pct"].append(float((rnd < act).mean()))

out = {"placebo": {}}
for name, r in placebo.items():
    out["placebo"][name] = {
        "actual": float(np.mean(r["actual"])),
        "shift_mean": float(np.mean(r["shift_mean"])),
        "shift_pct": float(np.mean(r["shift_pct"])),
        "shift_share_above_95": float(np.mean(np.array(r["shift_pct"]) > 0.95)),
        "random_mean": float(np.mean(r["random_mean"])),
        "random_pct": float(np.mean(r["random_pct"])),
        "random_share_above_95": float(np.mean(np.array(r["random_pct"]) > 0.95)),
        "n": len(r["actual"]),
    }
    # Per-stock test: average each stock's percentiles over seeds (seeds share the same
    # data, so they are not independent), then a one-sided Wilcoxon test of the ten
    # per-stock values against 0.5 (no timing skill).
    t = pd.DataFrame({"tk": r["tk"], "s": r["shift_pct"], "r": r["random_pct"]}).groupby("tk").mean()
    for col, key in (("s", "shift"), ("r", "random")):
        out["placebo"][name][f"{key}_stocks_above_half"] = int((t[col] > 0.5).sum())
        out["placebo"][name][f"{key}_wilcoxon_p"] = float(wilcoxon(t[col] - 0.5, alternative="greater").pvalue)
    out["placebo"][name]["n_stocks"] = len(t)

rows = []
for (seed, tk), d in store.items():
    df = cache.load_df(paths.PROCESSED / "full" / f"{tk}.parquet")
    pr = d["proba"]
    fwd = df["fwd_short"].reindex(pr.index)
    lab = df["label_short"].reindex(pr.index)
    ok = (fwd.notna() & lab.notna()).to_numpy()
    score = (pr["p_up"] - pr["p_down"]).to_numpy()[ok]
    y = lab.to_numpy()[ok]
    pred = np.array([-1, 0, 1])[pr[["p_down", "p_neu", "p_up"]].to_numpy()[ok].argmax(1)]
    vals, counts = np.unique(y, return_counts=True)
    rows.append({
        "seed": seed, "ticker": tk,
        "corr": float(np.corrcoef(score, fwd.to_numpy()[ok])[0, 1]),
        "acc": float((pred == y).mean()),
        "majority": float(counts.max() / counts.sum()),
        "auc_up": float(roc_auc_score((y == 1).astype(int), pr["p_up"].to_numpy()[ok])),
    })
cl = pd.DataFrame(rows)
out["classifier"] = {k: float(cl[k].mean()) for k in ("corr", "acc", "majority", "auc_up")}
out["classifier"]["majority_min"] = float(cl["majority"].min())
out["classifier"]["majority_max"] = float(cl["majority"].max())
out["classifier"]["auc_min"] = float(cl["auc_up"].min())
out["classifier"]["auc_max"] = float(cl["auc_up"].max())
out["classifier"]["n"] = len(cl)

# Fear & Greed usage after the coverage filter
rules = [r for d in store.values() for r in d["rules"]]
out["rules_total"] = len(rules)
out["rules_using_fear_greed"] = sum("fear_greed" in r[0] for r in rules)
if rules and len(rules[0]) >= 5:
    out["folds_with_fear_greed_available"] = int(sum(bool(r[4]) for r in rules))

(R / OUTNAME).write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
