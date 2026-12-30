"""Stock clustering: do pooled models trained on groups of similar stocks beat per-stock models?

1. Clusters are formed causally from the first training window only (the first 756 trading
   days, 2013-2015): hierarchical clustering (average linkage) on 1 - correlation of daily
   returns, cut into k clusters (k = 3 by default).
2. For each cluster, one LightGBM classifier (5-day label, same settings as the project) is
   trained on the pooled rows of its stocks, with walk-forward folds defined on dates
   (same protocol: expanding window, 252-day test blocks, 21-day embargo) and the
   per-fold coverage filter. A one-hot stock identifier is added as a feature.
3. Out-of-sample AUC (Up) and long/flat Sharpe (long when P(Up) > P(Down)) per stock are
   compared with per-stock models trained with the same seed (from horizons.json, h = 5).
Usage: clustering.py <horizons.json> <out.json> [k]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

from hybrid import paths
from hybrid.backtest.engine import backtest_positions
from hybrid.backtest.walkforward import walk_forward_folds
from hybrid.config import load_config
from hybrid.data import cache
from hybrid.evaluation.returns import sharpe
from hybrid.experiments.runner import covered
from hybrid.features.merge import feature_columns
from hybrid.models.gbm import make_gbm

H = json.loads(Path(sys.argv[1]).read_text())
OUT = Path(sys.argv[2])
K = int(sys.argv[3]) if len(sys.argv) > 3 else 3
SEED = H["seed"]
cfg = load_config()
wf = cfg.backtest.walkforward.model_copy(update={"test_size": 252, "step": 252})
costs = cfg.backtest.costs
tks = list(cfg.data.tickers)
dfs = {tk: cache.load_df(paths.PROCESSED / "full" / f"{tk}.parquet") for tk in tks}

rets = pd.DataFrame({tk: d["px_close"].pct_change() for tk, d in dfs.items()}).iloc[1:wf.train_min]
corr = rets.corr()
Z = linkage(squareform((1 - corr).to_numpy(), checks=False), method="average")
lab = dict(zip(tks, fcluster(Z, K, criterion="maxclust").tolist()))
clusters = {c: [t for t in tks if lab[t] == c] for c in sorted(set(lab.values()))}
print("clusters:", clusters, flush=True)

dates = sorted(set.intersection(*[set(d.dropna(subset=["label_short"]).index) for d in dfs.values()]))
dates = pd.DatetimeIndex(dates)
folds = walk_forward_folds(len(dates), wf)
rows = []
for c, members in clusters.items():
    fcols = sorted(set.intersection(*[set(feature_columns(dfs[t])) for t in members]))
    parts = []
    for t in members:
        x = dfs[t].loc[dfs[t].index.isin(dates), fcols + ["label_short", "px_close"]].copy()
        for t2 in members:
            x[f"is_{t2}"] = float(t == t2)
        x["_tk"] = t
        parts.append(x)
    pool = pd.concat(parts)
    ids = [f"is_{t}" for t in members]
    preds = []
    for f in folds:
        tr_d, te_d = dates[f.train_idx], dates[f.test_idx]
        train, test = pool[pool.index.isin(tr_d)], pool[pool.index.isin(te_d)]
        fc = covered(train, fcols) + (ids if len(members) > 1 else [])
        m = make_gbm(seed=SEED, n_jobs=4)
        m.fit(train[fc], train["label_short"])
        pr = pd.DataFrame(m.predict_proba(test[fc]), index=test.index, columns=["p_down", "p_neu", "p_up"])
        pr["_tk"] = test["_tk"].to_numpy()
        preds.append(pr)
    preds = pd.concat(preds)
    for t in members:
        pr = preds[preds["_tk"] == t]
        pr = pr[~pr.index.duplicated()]
        y = dfs[t]["label_short"].reindex(pr.index)
        pos = (pr["p_up"] > pr["p_down"]).astype("float64")
        rows.append({"ticker": t, "cluster": c, "size": len(members),
                     "auc_pooled": float(roc_auc_score((y == 1).astype(int), pr["p_up"])),
                     "sharpe_pooled": sharpe(backtest_positions(pos, dfs[t]["px_close"].reindex(pr.index), costs).net_returns)})
        print(rows[-1], flush=True)

t = pd.DataFrame(rows).set_index("ticker")
base = pd.DataFrame([r for r in H["rows"] if r["h"] == 5]).set_index("ticker")
t["auc_single"], t["sharpe_single"] = base["auc_up"], base["sharpe_clf"]
res = {"k": K, "clusters": clusters, "seed": SEED, "per_stock": t.reset_index().to_dict(orient="records")}
for m in ("auc", "sharpe"):
    d = (t[f"{m}_pooled"] - t[f"{m}_single"]).to_numpy()
    res[m] = {"pooled": float(t[f"{m}_pooled"].mean()), "single": float(t[f"{m}_single"].mean()),
              "diff": float(d.mean()), "p_wilcoxon": float(wilcoxon(d).pvalue), "pooled_better_on": int((d > 0).sum())}
OUT.write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != "per_stock"}, indent=1))
