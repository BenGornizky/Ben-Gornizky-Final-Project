"""Architecture diagram and example equity curves for the interim report."""
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from hybrid.backtest.baselines import buy_and_hold
from hybrid.backtest.engine import backtest_positions
from hybrid.config import load_config

R = Path(sys.argv[1])

# ---------------- architecture ----------------
fig, ax = plt.subplots(figsize=(9, 4.4))
ax.set_xlim(0, 100); ax.set_ylim(0, 50); ax.axis("off")

def box(x, y, w, h, text, fc="#dbe9f6", ec="#2b5c8a", ls="-", fs=7.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec=ec, ls=ls, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#444", lw=1.2))

box(1, 33, 20, 14, "Market data\nOHLCV prices (10 stocks,\n4 benchmarks), VIX")
box(1, 17, 20, 14, "Psychological signals\nFear & Greed (from 2021),\nbehavioural statistics")
box(1, 1, 20, 14, "Planned: news text\nFinBERT / VADER / LLM,\nGoogle Trends", fc="#f3f3f3", ec="#888", ls="--")
box(27, 17, 19, 30, "Feature engineering\n126 features per stock\n(technical indicators,\nlags, rolling statistics,\nsentiment)\n\nLabels: Up / Neutral /\nDown (5-day, 21-day)")
box(52, 33, 21, 14, "ML model\nLightGBM -> P(Up),\nP(Neutral), P(Down)")
box(52, 17, 21, 14, "Genetic Programming\nevolves a readable\nlong/flat trading rule")
box(52, 1, 21, 14, "Planned: stock clustering,\nOptuna tuning,\nLSTM / Transformer", fc="#f3f3f3", ec="#888", ls="--")
box(79, 22, 20, 14, "Hybrid filter\nlong only if ML long\nAND GP rule long", fc="#e2f0d9", ec="#4a7c2c")
box(79, 4, 20, 14, "Backtest and evaluation\ncosts, 1-day lag,\nSharpe, drawdown,\nsignificance tests", fc="#fde9d9", ec="#b5651d")
for y in (40, 24):
    arrow(21.5, y, 26.5, 32)
arrow(21.5, 8, 26.5, 22)
arrow(46.5, 38, 51.5, 40); arrow(46.5, 28, 51.5, 24)
arrow(73.5, 40, 78.5, 31); arrow(73.5, 24, 78.5, 28)
arrow(89, 21.5, 89, 18.5)
ax.text(49.5, 49, "Walk-forward protocol: every model sees only its own training fold (expanding window, 21-day embargo)",
        ha="center", fontsize=7.5, style="italic")
fig.tight_layout(); fig.savefig(R / "fig_arch.png", dpi=200); plt.close(fig)

# ---------------- equity curves ----------------
store = pickle.load(open(R / "oos_store.pkl", "rb"))
costs = load_config().backtest.costs
fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), sharey=False)
for ax, tk in zip(axes, ("AAPL", "XOM")):
    d = store[(1, tk)]
    pr = d["proba"]; gp = d["gp"].reindex(pr.index).fillna(0.0) > 0
    ml = pr["p_up"] > pr["p_down"]
    pos = {"ML (corrected rule)": ml.astype(float), "GP only": gp.astype(float),
           "Hybrid (corrected)": (ml & gp).astype(float), "Buy & hold": buy_and_hold(pr.index)}
    style = {"ML (corrected rule)": "#3182bd", "GP only": "#f58518", "Hybrid (corrected)": "#31a354", "Buy & hold": "#555555"}
    for n, p in pos.items():
        r = backtest_positions(p, d["close"], costs)
        ax.plot(r.equity.index, r.equity.values, label=n, color=style[n], lw=1.2, ls="--" if n == "Buy & hold" else "-")
    ax.set_title(f"{tk} (seed 1, net of costs)", fontsize=9)
    ax.tick_params(labelsize=7)
    ax.set_ylabel("Equity (start = 1)", fontsize=8)
axes[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(R / "fig_equity.png", dpi=200); plt.close(fig)
print("ok")
