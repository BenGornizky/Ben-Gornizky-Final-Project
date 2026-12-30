"""Summarize multi-seed results: tables, bootstrap tests, figures."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

R = Path(sys.argv[1])
M = json.loads((R / "multiseed.json").read_text(encoding="utf-8"))
seeds = sorted(M.keys(), key=int)
tickers = list(M[seeds[0]].keys())
names = {"ml": "ML only", "gp": "GP only", "hybrid": "Hybrid (filter)", "bh": "Buy & hold"}
rng = np.random.default_rng(0)

def arr(metric, approach):  # seeds x tickers
    return np.array([[M[s][t][approach][metric] for t in tickers] for s in seeds])

out = {"n_seeds": len(seeds), "seeds": seeds, "tickers": tickers}
sh = {a: arr("sharpe", a) for a in names}
out["per_ticker"] = {t: {a: {"mean": float(sh[a][:, i].mean()), "sd": float(sh[a][:, i].std(ddof=1)) if len(seeds) > 1 else 0.0}
                         for a in names} for i, t in enumerate(tickers)}
out["overall"] = {a: {"mean": float(sh[a].mean(axis=1).mean()),
                      "sd_over_seeds": float(sh[a].mean(axis=1).std(ddof=1)) if len(seeds) > 1 else 0.0,
                      "min_seed": float(sh[a].mean(axis=1).min()), "max_seed": float(sh[a].mean(axis=1).max())}
                  for a in names}
out["maxdd"] = {a: float(arr("max_drawdown", a).mean()) for a in names}
out["sortino"] = {a: float(arr("sortino", a).mean()) for a in names}
out["exposure"] = {a: float(arr("exposure", a).mean()) for a in names}
out["cagr"] = {a: float(arr("cagr", a).mean()) for a in names}

def boot(a, b, label):
    d_t = (sh[a] - sh[b]).mean(axis=0)  # per-ticker mean difference across seeds
    bs = [rng.choice(d_t, size=len(d_t), replace=True).mean() for _ in range(10000)]
    try:
        p = float(wilcoxon(d_t).pvalue)
    except ValueError:
        p = float("nan")
    per_seed = (sh[a] - sh[b]).mean(axis=1)
    out.setdefault("tests", {})[label] = {
        "mean_diff": float(d_t.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
        "wilcoxon_p": p, "tickers_a_better": int((d_t > 0).sum()), "n_tickers": len(d_t),
        "seeds_a_better": int((per_seed > 0).sum()), "n_seeds": len(per_seed)}

boot("gp", "ml", "GP vs ML")
boot("hybrid", "ml", "Hybrid vs ML")
boot("gp", "bh", "GP vs Buy&Hold")
boot("ml", "bh", "ML vs Buy&Hold")
boot("hybrid", "bh", "Hybrid vs Buy&Hold")

import pickle
_r = pickle.load(open(R / "returns.pkl", "rb"))
_idx = [s.index for s in _r.values()]
out["oos_start"] = str(min(i.min() for i in _idx).date())
out["oos_end"] = str(max(i.max() for i in _idx).date())

# rules (from last seed, last fold) and average depth
out["gp_depth_mean"] = float(np.mean([M[s][t]["gp_depth"] for s in seeds for t in tickers]))
out["example_rules"] = [{"ticker": t, "seed": seeds[0], "rule": M[seeds[0]][t]["gp_rules"][-1]} for t in ("AAPL", "MSFT", "XOM")]

# figures
cols = {"ml": "#4c78a8", "gp": "#f58518", "hybrid": "#54a24b", "bh": "#7f7f7f"}
fig, ax = plt.subplots(figsize=(5.6, 3.4))
xs = np.arange(len(names))
ax.bar(xs, [out["overall"][a]["mean"] for a in names], yerr=[out["overall"][a]["sd_over_seeds"] for a in names],
       color=[cols[a] for a in names], capsize=4)
ax.set_xticks(xs, [names[a] for a in names], fontsize=8)
ax.set_ylabel("Mean out-of-sample Sharpe")
ax.axhline(0, color="k", lw=0.6)
ax.set_title(f"Mean Sharpe over 10 stocks (error bars: s.d. over {len(seeds)} seeds)", fontsize=9)
fig.tight_layout(); fig.savefig(R / "fig_overall.png", dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(7.2, 3.4))
w = 0.2
for k, a in enumerate(names):
    ax.bar(np.arange(len(tickers)) + (k - 1.5) * w, [out["per_ticker"][t][a]["mean"] for t in tickers], w, label=names[a], color=cols[a])
ax.set_xticks(np.arange(len(tickers)), tickers, fontsize=8)
ax.set_ylabel("Sharpe (mean over seeds)")
ax.axhline(0, color="k", lw=0.6)
ax.legend(fontsize=7, ncol=4)
fig.tight_layout(); fig.savefig(R / "fig_per_ticker.png", dpi=200); plt.close(fig)

(R / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps({k: out[k] for k in ("overall", "tests", "maxdd", "exposure", "gp_depth_mean")}, indent=1))
