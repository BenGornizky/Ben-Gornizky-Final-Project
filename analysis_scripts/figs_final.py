"""Extra figures for the final thesis, slides and poster, read from the result JSON files.
Usage: figs_final.py <raw_runs_dir>   (writes into <raw_runs_dir>/figs_final/)"""
import json
import sys
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = Path(sys.argv[1])
O = R / "figs_final"
O.mkdir(exist_ok=True)
J = lambda *p: json.loads((R.joinpath(*p)).read_text()) if R.joinpath(*p).exists() else None
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
C = {"ML": "#4C72B0", "GP": "#DD8452", "Hybrid": "#55A868", "B&H": "#8C8C8C"}

large = (R / "large_none" / "variants.json").exists()
K = J("large_none", "skill.json") if large else J("results3", "skill.json")
V = J("large_none", "variants.json") if large else J("results3", "variants.json")

# 1. placebo: actual vs placebo Sharpe and percentile
names = [("ML (P_up>P_down)", "ML"), ("GP", "GP"), ("Hybrid (P_up>P_down & GP)", "Hybrid")]
fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
x = np.arange(3)
act = [K["placebo"][n]["actual"] for n, _ in names]
shf = [K["placebo"][n]["shift_mean"] for n, _ in names]
rnd = [K["placebo"][n]["random_mean"] for n, _ in names]
ax[0].bar(x - 0.27, act, 0.27, label="Actual (coloured)", color=[C[s] for _, s in names])
ax[0].bar(x, shf, 0.27, label="Timing-shift placebo", color="#BBBBBB")
ax[0].bar(x + 0.27, rnd, 0.27, label="Matched random", color="#DDDDDD", edgecolor="#999999")
ax[0].set_xticks(x, [s for _, s in names]); ax[0].set_ylabel("Mean Sharpe ratio"); ax[0].legend(frameon=False, fontsize=8)
ax[0].set_title("Actual vs placebo Sharpe")
pc = [K["placebo"][n]["shift_pct"] for n, _ in names]
pr = [K["placebo"][n]["random_pct"] for n, _ in names]
ax[1].bar(x - 0.2, pc, 0.4, label="Solid: vs timing shift", color=[C[s] for _, s in names])
ax[1].bar(x + 0.2, pr, 0.4, label="Light: vs matched random", color=[C[s] for _, s in names], alpha=0.5)
ax[1].axhline(0.5, color="k", ls="--", lw=1); ax[1].text(2.45, 0.51, "chance", fontsize=8, ha="right")
ax[1].set_ylim(0, 1); ax[1].set_xticks(x, [s for _, s in names]); ax[1].set_ylabel("Percentile among placebos")
ax[1].set_title("Timing skill (0.5 = none)"); ax[1].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(O / "fig_placebo.png", dpi=200); plt.close(fig)

# 2. ablation
A = J("large_ablation.json") or J("results3", "ablation.json")
fig, ax = plt.subplots(figsize=(6.5, 3.2))
sets = [("full", "All features"), ("no_psych", "No psychological"), ("no_external", "No VIX / F&G")]
sets = [s for s in sets if s[0] in A]
w = 0.8 / len(sets)
for i, (k, lbl) in enumerate(sets):
    ax.bar(np.arange(3) + (i - (len(sets) - 1) / 2) * w, [A[k][m] for m in ("ML", "GP", "Hybrid")], w, label=lbl,
           color=["#333333", "#999999", "#DDDDDD"][i], edgecolor="#333333")
ax.set_xticks(np.arange(3), ["ML", "GP", "Hybrid"]); ax.set_ylabel("Mean Sharpe ratio"); ax.legend(frameon=False, fontsize=8)
ax.set_title("Ablation of psychological features")
fig.tight_layout(); fig.savefig(O / "fig_ablation.png", dpi=200); plt.close(fig)

# 3. headline overview bar for slides/poster
order = [("ML (P_up>P_down)", "ML"), ("GP", "GP"), ("Hybrid (P_up>P_down & GP)", "Hybrid"), ("Buy & hold", "B&H")]
fig, ax = plt.subplots(figsize=(5.5, 3.2))
vals = [V["lag1"][n]["sharpe"] for n, _ in order]
ax.bar([s for _, s in order], vals, color=[C[s] for _, s in order])
for i, v in enumerate(vals):
    ax.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=9)
ax.set_ylabel("Mean out-of-sample Sharpe"); ax.set_title("Net of costs, 10 stocks, 2016-2023")
fig.tight_layout(); fig.savefig(O / "fig_headline.png", dpi=200); plt.close(fig)
print("figures in", O, "large" if large else "reduced")
