"""Compare a run with extra features (news or attention/social) against the main run.
Per-stock Sharpe (ML corrected rule, GP, hybrid) and ML AUC, mean over seeds; paired
bootstrap CI and two-sided Wilcoxon of (with extra - main). Also the share of GP rules that
use an extra terminal.
Usage: extra_compare.py <main_store.pkl> <extra_run_dir (s*/oos_store.pkl)> <key> <out.json>"""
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

MAIN, EXT, KEY, OUT = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
costs = load_config().backtest.costs
rng = np.random.default_rng(0)
main = pickle.load(open(MAIN, "rb"))
ext = {}
for p in sorted(EXT.glob("s*/oos_store.pkl")):
    ext.update(pickle.load(open(p, "rb")))
pickle.dump(ext, open(EXT / "oos_store.pkl", "wb"))
seeds = sorted({s for s, _ in ext})
main = {k: v for k, v in main.items() if k[0] in seeds}
lab = {}


def stats(st):
    rows = []
    for (seed, tk), d in st.items():
        pr = d["proba"]
        ml = pr["p_up"] > pr["p_down"]
        gp = d["gp"].reindex(pr.index).fillna(0.0) > 0
        if tk not in lab:
            lab[tk] = cache.load_df(paths.PROCESSED / "full" / f"{tk}.parquet")["label_short"]
        y = lab[tk].reindex(pr.index)
        ok = y.notna()
        r = {"seed": seed, "tk": tk, "auc": roc_auc_score((y[ok] == 1).astype(int), pr["p_up"][ok])}
        for n, pos in (("ML", ml), ("GP", gp), ("Hybrid", ml & gp)):
            r[n] = sharpe(backtest_positions(pos.astype("float64"), d["close"], costs).net_returns)
        rows.append(r)
    return pd.DataFrame(rows).groupby("tk").mean(numeric_only=True)


A, Bx = stats(main), stats(ext)
out = {"seeds": len(seeds), "full": {c: float(A[c].mean()) for c in ("ML", "GP", "Hybrid", "auc")},
       KEY: {c: float(Bx[c].mean()) for c in ("ML", "GP", "Hybrid", "auc")}}
for c in ("ML", "GP", "Hybrid", "auc"):
    d = (Bx[c] - A[c]).to_numpy()
    bs = [rng.choice(d, len(d)).mean() for _ in range(5000)]
    out[KEY][f"{c}_minus_full"] = {"diff": float(d.mean()), "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                                   "p_wilcoxon": float(wilcoxon(d).pvalue), "extra_better_on": int((d > 0).sum())}
rules = [r for d in ext.values() for r in d["rules"]]
if rules and len(rules[0]) >= 6:
    extra_terms = sorted({t for r in rules for t in r[5]})
    out["news_rules_share" if KEY == "with_news" else "extra_rules_share"] = float(np.mean([any(t in r[0] for t in extra_terms) for r in rules])) if extra_terms else 0.0
    out["folds_with_extra_terminal"] = float(np.mean([bool(r[5]) for r in rules]))
    out["extra_terminals"] = extra_terms
out["per_stock"] = {"full": A.to_dict(orient="index"), KEY: Bx.to_dict(orient="index")}
OUT.write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "per_stock"}, indent=1))
