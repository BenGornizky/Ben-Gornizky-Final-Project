"""Ablation: full features vs no_psych vs no_external. Per-stock Sharpe (avg over seeds), paired
diff vs full with bootstrap CI and two-sided Wilcoxon; ML AUC. Usage: ablation_compare.py <raw_runs_dir> [large]
(large: compares large_none with large_no_external and writes large_ablation.json)"""
import json, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score
from hybrid import paths
from hybrid.backtest.engine import backtest_positions
from hybrid.config import load_config
from hybrid.data import cache
from hybrid.evaluation.returns import sharpe

R = Path(sys.argv[1]); LARGE = len(sys.argv) > 2 and sys.argv[2] == "large"; costs = load_config().backtest.costs; rng = np.random.default_rng(0)
def load(name):
    if name == "full" and not LARGE:
        return pickle.load(open(R / "results3" / "oos_store.pkl", "rb"))
    d = R / (("large_none" if name == "full" else f"large_{name}") if LARGE else f"abl_{name}")
    st = {}
    for p in sorted(d.glob("s*/oos_store.pkl")): st.update(pickle.load(open(p, "rb")))
    pickle.dump(st, open(d / "oos_store.pkl", "wb")); return st
labels = {}
def stats_for(st):
    rows = []
    for (seed, tk), d in st.items():
        pr = d["proba"]; gp = d["gp"].reindex(pr.index).fillna(0.0) > 0; ml = pr["p_up"] > pr["p_down"]
        if tk not in labels: labels[tk] = cache.load_df(paths.PROCESSED / "full" / f"{tk}.parquet")["label_short"]
        y = labels[tk].reindex(pr.index); ok = y.notna()
        row = {"seed": seed, "tk": tk, "auc": roc_auc_score((y[ok] == 1).astype(int), pr["p_up"][ok])}
        for n, pos in (("ML", ml), ("GP", gp), ("Hybrid", ml & gp)):
            row[n] = sharpe(backtest_positions(pos.astype("float64"), d["close"], costs).net_returns)
        rows.append(row)
    return pd.DataFrame(rows).groupby("tk").mean(numeric_only=True)
NAMES = ("full", "no_external") if LARGE else ("full", "no_psych", "no_external")
V = {k: stats_for(load(k)) for k in NAMES}
out = {}
for k, t in V.items():
    out[k] = {c: float(t[c].mean()) for c in ("ML", "GP", "Hybrid", "auc")}
for k in NAMES[1:]:
    for c in ("ML", "GP", "Hybrid", "auc"):
        d = (V["full"][c] - V[k][c]).to_numpy()
        bs = [rng.choice(d, len(d)).mean() for _ in range(5000)]
        out[k][f"{c}_full_minus"] = {"diff": float(d.mean()), "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                                     "p_wilcoxon": float(wilcoxon(d).pvalue), "full_better_on": int((d > 0).sum())}
(R / ("large_ablation.json" if LARGE else "ablation.json")).write_text(json.dumps(out, indent=1))
for k, v in out.items():
    print(k, {c: round(v[c], 3) for c in ("ML", "GP", "Hybrid", "auc")})
    for c in ("ML", "GP", "Hybrid", "auc"):
        if f"{c}_full_minus" in v: x = v[f"{c}_full_minus"]; print("   full -", k, c, round(x["diff"], 3), [round(a, 3) for a in x["ci95"]], "p=%.3f" % x["p_wilcoxon"], "better on", x["full_better_on"], "/10")
