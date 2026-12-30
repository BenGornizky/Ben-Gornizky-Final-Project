"""Combine model-family runs over several seeds (ml_models.py outputs) into one summary.
Per stock, each metric is averaged over seeds; the summary is the mean over stocks, and every
model is compared with fixed-setting LightGBM by a two-sided Wilcoxon test over the per-stock
means (as in ml_models.py). Also reports the across-seed s.d. of the stock-mean AUC and Sharpe.
Usage: ml_models_combine.py <out.json> <run1.json> <run2.json> [...]"""
import json
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

OUT, RUNS = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
runs = [json.loads(p.read_text()) for p in RUNS]
rows = pd.DataFrame([{**r, "seed": run["seed"]} for run in runs for r in run["rows"]])
metrics = ["auc_up", "sharpe", "exposure", "shift_pct"]
per_stock = rows.groupby(["model", "ticker"])[metrics].mean()
summary = per_stock.groupby("model").mean().to_dict(orient="index")
by_seed = rows.groupby(["model", "seed"])[["auc_up", "sharpe"]].mean()
for m in summary:
    summary[m]["auc_up_sd_over_seeds"] = float(by_seed.loc[m, "auc_up"].std(ddof=1))
    summary[m]["sharpe_sd_over_seeds"] = float(by_seed.loc[m, "sharpe"].std(ddof=1))
base = per_stock.loc["lgbm"]
for m in summary:
    if m == "lgbm":
        continue
    for k in ("auc_up", "sharpe"):
        d = (per_stock.loc[m][k] - base[k]).dropna()
        summary[m][f"{k}_vs_lgbm_diff"] = float(d.mean())
        summary[m][f"{k}_vs_lgbm_p"] = float(wilcoxon(d).pvalue)
        summary[m][f"{k}_vs_lgbm_better_on"] = int((d > 0).sum())
seeds = sorted(int(r["seed"]) for r in runs)
OUT.write_text(json.dumps({"seed": ",".join(map(str, seeds)), "seeds": seeds, "summary": summary,
                           "rows": rows.to_dict(orient="records")}, indent=1))
print(json.dumps(summary, indent=1))
