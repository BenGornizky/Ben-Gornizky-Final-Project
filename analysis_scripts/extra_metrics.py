"""Per-regime Sharpe, high-fear vs calm Sharpe, information ratio vs buy-and-hold and the
complexity-adjusted return, from a saved OOS store. Usage: extra_metrics.py <run_dir>
(reads <run_dir>/oos_store.pkl, writes <run_dir>/extra.json).

Regimes: SPY close vs its 200-day moving average and the 20-day slope of that average
(bull: above and rising; bear: below and falling; otherwise sideways); causal at each day.
High fear: days with VIX at or above the 80th percentile of the out-of-sample period
(a descriptive split, not a trading rule)."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from hybrid import paths
from hybrid.backtest.engine import backtest_positions
from hybrid.config import load_config
from hybrid.data import cache
from hybrid.evaluation.custom_metrics import complexity_adjusted_return, information_ratio, sentiment_weighted_profit
from hybrid.evaluation.regimes import label_regimes
from hybrid.evaluation.returns import sharpe

R = Path(sys.argv[1])
store = pickle.load(open(R / "oos_store.pkl", "rb"))
costs = load_config().backtest.costs
regime = label_regimes(cache.load_df(paths.RAW / "prices" / "SPY.parquet")["close"])
vix = cache.load_df(paths.RAW / "prices" / "VIX.parquet")["close"]

rows = []
for (seed, tk), d in store.items():
    pr = d["proba"]
    ml = pr["p_up"] > pr["p_down"]
    gp = d["gp"].reindex(pr.index).fillna(0.0) > 0
    strat = {"ML": ml, "GP": gp, "Hybrid": ml & gp, "Buy & hold": pd.Series(True, index=pr.index)}
    rets = {k: backtest_positions(v.astype("float64"), d["close"], costs).net_returns for k, v in strat.items()}
    depth = float(np.mean([r[1] for r in d["rules"]]))
    reg = regime.reindex(rets["ML"].index)
    for k, r in rets.items():
        row = {"seed": seed, "tk": k and tk, "strategy": k}
        for g in ("bull", "bear", "sideways"):
            row[f"sharpe_{g}"] = sharpe(r[reg == g]) if (reg == g).sum() > 20 else np.nan
            row[f"share_{g}"] = float((reg == g).mean())
        sw = sentiment_weighted_profit(r, vix)
        row["sharpe_high_fear"], row["sharpe_calm"] = sw["sharpe_high_fear"], sw["sharpe_calm"]
        if k != "Buy & hold":
            ir = information_ratio(r, rets["Buy & hold"])
            row["info_ratio"] = ir
            if k == "GP":
                row["complexity_adj"] = complexity_adjusted_return(ir, depth)
                row["gp_depth"] = depth
        rows.append(row)
t = pd.DataFrame(rows)
per_stock = t.groupby(["strategy", "tk"]).mean(numeric_only=True)
out = per_stock.groupby("strategy").mean().to_dict(orient="index")
out = {k: {a: (None if pd.isna(b) else float(b)) for a, b in v.items()} for k, v in out.items()}
(R / "extra.json").write_text(json.dumps(out, indent=1))
for k, v in out.items():
    print(k, {a: round(b, 3) for a, b in v.items() if b is not None and not a.startswith("share")})
print("regime shares:", {g: round(out["ML"][f"share_{g}"], 3) for g in ("bull", "bear", "sideways")})
