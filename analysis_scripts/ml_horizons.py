"""ML at three horizons (1, 5, 21 trading days): 3-class classifier + regression head.

Same walk-forward protocol as the main runs (expanding window, 252-day test blocks,
21-day embargo >= longest horizon, per-fold coverage filter). For each horizon:
  - classifier (LightGBM, same settings as the project): AUC for Up, accuracy vs majority,
    long/flat strategy (long when P(Up) > P(Down)) Sharpe net of costs and its
    circular-shift placebo percentile;
  - regressor (LightGBM regressor, same tree settings): RMSE and MAE of the h-day return
    forecast vs two naive forecasts (zero, and the training-window mean), information
    coefficient (correlation of forecast and outcome), sign accuracy, and the long/flat
    strategy long when the forecast > 0.
Positions are held one day at a time; for h > 1 the signal is refreshed daily.
Usage: ml_horizons.py <out.json> [seed]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import roc_auc_score

from hybrid import paths
from hybrid.backtest.engine import backtest_positions
from hybrid.backtest.walkforward import walk_forward_folds
from hybrid.config import load_config, set_seeds
from hybrid.data import cache
from hybrid.evaluation.returns import sharpe
from hybrid.experiments.runner import covered
from hybrid.features.merge import feature_columns
from hybrid.labeling.labels import directional_label, forward_return, neutral_band
from hybrid.models.gbm import make_gbm

OUT = Path(sys.argv[1])
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 1
cfg = load_config()
wf = cfg.backtest.walkforward.model_copy(update={"test_size": 252, "step": 252})
costs = cfg.backtest.costs
set_seeds(SEED, cfg.repro.deterministic)
rng = np.random.default_rng(0)
REG = dict(n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=30, subsample=0.8,
           subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, n_jobs=2, verbose=-1, random_state=SEED)


def sh(pos, close):
    return sharpe(backtest_positions(pos.astype("float64"), close, costs).net_returns)


def shift_pct(pos, close, n=100):
    a, m = pos.to_numpy(), len(pos)
    act = sh(pos, close)
    sims = [sh(pd.Series(np.roll(a, int(rng.integers(21, m - 21))), index=pos.index), close) for _ in range(n)]
    return float((np.array(sims) < act).mean())


rows = []
for tk in cfg.data.tickers:
    df = cache.load_df(paths.PROCESSED / "full" / f"{tk}.parquet")
    close = df["px_close"]
    fcols = feature_columns(df)
    for h in (1, 5, 21):
        fwd = forward_return(close, h)
        lab = directional_label(fwd, neutral_band(close, h, cfg.labeling))
        d = df[fcols + ["px_close"]].assign(_y=lab, _r=fwd).dropna(subset=["_y", "_r"])
        P, R, Y, F, M = [], [], [], [], []
        for fold in walk_forward_folds(len(d), wf):
            train, test = fold.slice(d)
            fc = covered(train, fcols)
            clf = make_gbm(seed=SEED, n_jobs=2)
            clf.fit(train[fc], train["_y"])
            P.append(pd.DataFrame(clf.predict_proba(test[fc]), index=test.index, columns=["p_down", "p_neu", "p_up"]))
            reg = LGBMRegressor(**REG).fit(train[fc], train["_r"])
            R.append(pd.Series(reg.predict(test[fc]), index=test.index))
            M.append(pd.Series(train["_r"].mean(), index=test.index))
        P = pd.concat(P); P = P[~P.index.duplicated()]
        R = pd.concat(R); R = R[~R.index.duplicated()]
        M = pd.concat(M); M = M[~M.index.duplicated()]
        y, r, c = d["_y"].reindex(P.index), d["_r"].reindex(P.index), close.reindex(P.index)
        vals, cnt = np.unique(y, return_counts=True)
        pred = np.array([-1, 0, 1])[P[["p_down", "p_neu", "p_up"]].to_numpy().argmax(1)]
        pos_c, pos_r = P["p_up"] > P["p_down"], R > 0
        rows.append({
            "ticker": tk, "h": h, "n": len(P),
            "auc_up": float(roc_auc_score((y == 1).astype(int), P["p_up"])),
            "acc": float((pred == y.to_numpy()).mean()), "majority": float(cnt.max() / cnt.sum()),
            "sharpe_clf": sh(pos_c, c), "exposure_clf": float(pos_c.mean()), "shift_pct_clf": shift_pct(pos_c, c),
            "rmse": float(np.sqrt(((R - r) ** 2).mean())), "mae": float((R - r).abs().mean()),
            "rmse_zero": float(np.sqrt((r ** 2).mean())), "mae_zero": float(r.abs().mean()),
            "rmse_mean": float(np.sqrt(((M - r) ** 2).mean())), "mae_mean": float((M - r).abs().mean()),
            "ic": float(np.corrcoef(R, r)[0, 1]), "sign_acc": float((np.sign(R) == np.sign(r)).mean()),
            "up_share": float((r > 0).mean()),
            "sharpe_reg": sh(pos_r, c), "exposure_reg": float(pos_r.mean()), "shift_pct_reg": shift_pct(pos_r, c),
            "sharpe_bh": sh(pd.Series(1.0, index=c.index), c),
        })
        print(tk, h, {k: round(v, 3) for k, v in rows[-1].items() if isinstance(v, float)}, flush=True)

t = pd.DataFrame(rows)
summary = t.drop(columns="ticker").groupby("h").mean().to_dict(orient="index")
for h in summary:
    s = t[t.h == h]
    summary[h]["rmse_ratio_vs_zero_max"] = float((s.rmse / s.rmse_zero).max())
    summary[h]["rmse_ratio_vs_zero_min"] = float((s.rmse / s.rmse_zero).min())
    summary[h]["stocks_rmse_below_zero_forecast"] = int((s.rmse < s.rmse_zero).sum())
    summary[h]["stocks_rmse_below_mean_forecast"] = int((s.rmse < s.rmse_mean).sum())
OUT.write_text(json.dumps({"seed": SEED, "summary": {str(k): v for k, v in summary.items()}, "rows": rows}, indent=1))
print(json.dumps(summary, indent=1))
