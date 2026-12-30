"""Read-only audit checks (no project files modified)."""
import json
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd

S = Path(r"C:\Users\BENGOR~1\AppData\Local\Temp\claude\a11295f731569a07\49e23b55-4e28-4bab-9a72-d2d08958a76c\scratchpad")
H = S / "handover" / "hybrid-trend-prediction"
store = pickle.load(open(S / "results2" / "oos_store.pkl", "rb"))

# 1. rules using sent_fear_greed / other sentiment terminals
rules = [(k, r[0]) for k, d in store.items() for r in d["rules"]]
fg = [x for x in rules if "fear_greed" in x[1]]
sent = [x for x in rules if "sent_" in x[1]]
print(f"rules total={len(rules)}  using fear_greed={len(fg)}  using any sent_*={len(sent)}")
for k, e in fg[:6]:
    print("  FG rule", k, e)
red = [x for x in rules if re.search(r"\((\w+) - \1\)", x[1]) or re.search(r"\((\w+) (>|<) \1\)", x[1])]
print(f"rules with x-x / x>x style redundancy: {len(red)} of {len(rules)}")
const_rules = [x for x in rules if x[1] in ("True", "False")]
print("constant rules:", len(const_rules))

# 2. independent recomputation of Sharpe / B&H from raw prices and stored positions
def sharpe(r):
    r = r.dropna(); return np.sqrt(252) * r.mean() / r.std(ddof=1)
d = store[(1, "AAPL")]
px = pd.read_parquet(H / "data" / "raw" / "prices" / "AAPL.parquet")["close"]
idx = d["proba"].index
bh = px.reindex(idx).pct_change().fillna(0.0)
print("independent B&H Sharpe AAPL (OOS window, gross):", round(sharpe(bh), 3))
gp = (d["gp"].reindex(idx).fillna(0.0) > 0).astype(float)
held = gp.shift(1).fillna(0.0)
gross = held * px.reindex(idx).pct_change().fillna(0.0)
turn = held.diff().abs().fillna(0.0); turn.iloc[0] = held.iloc[0]
net = gross - turn * 0.001
print("independent GP Sharpe AAPL net:", round(sharpe(net), 3))

# 3. friend's JSON vs RESULTS.md vs my reproduction (fast matrix, seed 42)
fj = json.loads((S / "handover" / "full_matrix_friend.json").read_text(encoding="utf-8"))
mine = json.loads((H / "outputs" / "full_matrix.json").read_text(encoding="utf-8"))
for key in ("ml_only", "gp_only", "hybrid_filter", "buy_hold"):
    a = np.array([fj[t]["sharpe"][key] for t in fj]); b = np.array([mine[t]["sharpe"][key] for t in fj])
    print(f"{key:14s} friend mean={a.mean():.2f}  rerun mean={b.mean():.2f}  max|diff| per stock={np.abs(a-b).max():.2f}  mean|diff|={np.abs(a-b).mean():.2f}")

# 4. price-data drift between friend's snapshot sizes: rows & adjusted close continuity
for t in ("AAPL", "XOM"):
    p = pd.read_parquet(H / "data" / "raw" / "prices" / f"{t}.parquet")
    print(t, "rows", len(p), p.index.min().date(), p.index.max().date(), "nulls", int(p.isna().sum().sum()))

# 5. exposure vs base rate; fear&greed availability inside OOS windows
fgdf = pd.read_parquet(H / "data" / "interim" / "sentiment.parquet")
fgd = fgdf[fgdf["signal"] == "fear_greed"]["date"]
print("F&G coverage:", fgd.min().date(), "->", fgd.max().date(), "n=", len(fgd))
oos0 = min(d["proba"].index.min() for d in store.values())
print("OOS starts", oos0.date(), "-> share of OOS days with F&G available:",
      round(float((pd.DatetimeIndex(sorted(set(idx))) >= fgd.min()).mean()), 3))

# 6. does the ML model have any signal? mean P_up vs label base rate, and AUC-like check via correlation with fwd 5d return
rows = []
for (seed, tk), d in store.items():
    if seed != 1: continue
    df = pd.read_parquet(H / "data" / "processed" / "full" / f"{tk}.parquet")
    fwd = df["fwd_short"].reindex(d["proba"].index)
    lab = df["label_short"].reindex(d["proba"].index)
    ok = fwd.notna()
    rows.append((tk, float(np.corrcoef(d["proba"]["p_up"][ok] - d["proba"]["p_down"][ok], fwd[ok])[0, 1]),
                 float((d["proba"][["p_down", "p_neu", "p_up"]].to_numpy().argmax(1)[ok.to_numpy()] == (lab[ok].map({-1: 0, 0: 1, 1: 2}).to_numpy())).mean())))
print("per-stock corr(P_up-P_down, fwd5d) and 3-class accuracy (seed1):")
for r in rows:
    print(f"  {r[0]:6s} corr={r[1]:+.3f} acc={r[2]:.3f}")
print("mean corr", round(np.mean([r[1] for r in rows]), 3), "mean acc", round(np.mean([r[2] for r in rows]), 3))
