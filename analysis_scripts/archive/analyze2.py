"""Figures + auxiliary summary for the report, from variants.json and oos_store.pkl."""
import json
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = Path(sys.argv[1])
V = json.loads((R / "variants.json").read_text(encoding="utf-8"))
store = pickle.load(open(R / "oos_store.pkl", "rb"))

idx = [d["proba"].index for d in store.values()]
aux = {"oos_start": str(min(i.min() for i in idx).date()), "oos_end": str(max(i.max() for i in idx).date())}
aux["gp_depth_mean"] = float(np.mean([r[1] for d in store.values() for r in d["rules"]]))
aux["gp_size_mean"] = float(np.mean([r[2] for d in store.values() for r in d["rules"]]))
seed0 = min(s for s, _ in store)
aux["example_rules"] = [{"ticker": t, "rule": store[(seed0, t)]["rules"][-1][0]} for t in ("AAPL", "MSFT", "XOM")]
aux["seed0"] = seed0
(R / "run_info.json").write_text(json.dumps(aux, indent=1), encoding="utf-8")

short = {"ML (P_up>0.5) [original]": "ML\n(orig. rule)", "ML (P_up>P_down)": "ML\n(corrected)", "GP": "GP",
         "Hybrid (P_up>0.5 & GP) [original]": "Hybrid\n(orig.)", "Hybrid (P_up>P_down & GP)": "Hybrid\n(corrected)",
         "Buy & hold": "Buy &\nhold"}
cols = ["#9ecae1", "#3182bd", "#f58518", "#a1d99b", "#31a354", "#7f7f7f"]
names = list(short)
fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.bar(range(len(names)), [V["lag1"][n]["sharpe"] for n in names], yerr=[V["lag1"][n]["sd_seeds"] for n in names],
       color=cols, capsize=3)
ax.set_xticks(range(len(names)), [short[n] for n in names], fontsize=7)
ax.axhline(0, color="k", lw=0.6)
ax.set_ylabel("Mean out-of-sample Sharpe")
ax.set_title(f"Mean Sharpe over 10 stocks (error bars: s.d. over {len(V['seeds'])} seeds)", fontsize=9)
fig.tight_layout(); fig.savefig(R / "fig_overall.png", dpi=200); plt.close(fig)

sel = ["ML (P_up>0.5) [original]", "ML (P_up>P_down)", "GP", "Hybrid (P_up>P_down & GP)", "Buy & hold"]
selc = [cols[0], cols[1], cols[2], cols[4], cols[5]]
tks = V["tickers"]
fig, ax = plt.subplots(figsize=(7.2, 3.4))
w = 0.16
for k, n in enumerate(sel):
    ax.bar(np.arange(len(tks)) + (k - 2) * w, [V["per_ticker_lag1"][n][t] for t in tks], w, label=short[n].replace("\n", " "), color=selc[k])
ax.set_xticks(range(len(tks)), tks, fontsize=8)
ax.axhline(0, color="k", lw=0.6)
ax.set_ylabel("Sharpe (mean over seeds)")
ax.legend(fontsize=6.5, ncol=5, loc="upper right")
fig.tight_layout(); fig.savefig(R / "fig_per_ticker.png", dpi=200); plt.close(fig)
print(json.dumps(aux, indent=1))
