"""Final architecture diagram (all extensions evaluated in the thesis).
Usage: fig_arch_final.py <out_dir>"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

R = Path(sys.argv[1])
fig, ax = plt.subplots(figsize=(9, 4.4))
ax.set_xlim(0, 100); ax.set_ylim(0, 50); ax.axis("off")


def box(x, y, w, h, text, fc="#dbe9f6", ec="#2b5c8a", ls="-", fs=7.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec=ec, ls=ls, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#444", lw=1.2))


box(1, 33, 20, 14, "Market data\nOHLCV prices (10 stocks,\n4 benchmarks), VIX")
box(1, 17, 20, 14, "Psychological signals\nFear & Greed (from 2021),\nbehavioural statistics")
box(1, 1, 20, 14, "Text and attention\nFinBERT news, VADER tweets,\nGoogle Trends, Wikipedia", fc="#fff2cc", ec="#b08d00")
box(27, 17, 19, 30, "Feature engineering\n126 features per stock\n(technical indicators,\nlags, rolling statistics,\nsentiment)\n\nLabels: Up / Neutral /\nDown (1-, 5-, 21-day)")
box(52, 33, 21, 14, "ML model\nLightGBM -> P(Up),\nP(Neutral), P(Down)")
box(52, 17, 21, 14, "Genetic Programming\nevolves a readable\nlong/flat trading rule")
box(52, 1, 21, 14, "Model variants\ntuned LightGBM, RF,\nLSTM, Transformer,\npooled cluster models", fc="#fff2cc", ec="#b08d00")
box(79, 22, 20, 14, "Hybrid filter\nlong only if ML long\nAND GP rule long", fc="#e2f0d9", ec="#4a7c2c")
box(79, 4, 20, 14, "Backtest and evaluation\ncosts, 1-day lag,\nplacebos, ablations,\nsignificance tests", fc="#fde9d9", ec="#b5651d")
for y in (40, 24):
    arrow(21.5, y, 26.5, 32)
arrow(21.5, 8, 26.5, 22)
arrow(46.5, 38, 51.5, 40); arrow(46.5, 28, 51.5, 24)
arrow(73.5, 40, 78.5, 31); arrow(73.5, 24, 78.5, 28)
arrow(89, 21.5, 89, 18.5)
ax.text(49.5, 49, "Walk-forward protocol: every model sees only its own training fold (expanding window, 21-day embargo)",
        ha="center", fontsize=7.5, style="italic")
ax.text(49.5, -1.5, "Yellow: extensions evaluated as separate experiments (Sections 7.6-7.7 and 7.11-7.13)", ha="center", fontsize=7, color="#555")
fig.tight_layout(); fig.savefig(R / "fig_arch.png", dpi=200); plt.close(fig)
print("wrote", R / "fig_arch.png")
