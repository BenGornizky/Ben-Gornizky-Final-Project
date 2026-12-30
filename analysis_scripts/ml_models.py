"""Compare ML model families on the 5-day label under the same walk-forward protocol.

Models: LightGBM (project settings), LightGBM tuned with Optuna INSIDE each training window
(inner validation = last 20% of the training window after a 21-day gap; the test block is
never used for tuning), Random Forest, LSTM and a small Transformer encoder (sequence of the
last 20 days of features, z-scored with training statistics).
Metrics per stock: AUC (Up vs not Up), long/flat Sharpe with the rule P(Up) > P(Down), time in
market, and the circular-shift placebo percentile.
Usage: ml_models.py <out.json> [seed] [models comma list]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import torch
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss, roc_auc_score

from hybrid import paths
from hybrid.backtest.engine import backtest_positions
from hybrid.backtest.walkforward import walk_forward_folds
from hybrid.config import load_config, set_seeds
from hybrid.data import cache
from hybrid.evaluation.returns import sharpe
from hybrid.experiments.runner import covered
from hybrid.features.merge import feature_columns
from hybrid.models.gbm import _DEFAULTS as GBM

OUT = Path(sys.argv[1])
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 1
MODELS = sys.argv[3].split(",") if len(sys.argv) > 3 else ["lgbm", "lgbm_tuned", "rf", "lstm", "transformer"]
cfg = load_config()
wf = cfg.backtest.walkforward.model_copy(update={"test_size": 252, "step": 252})
costs = cfg.backtest.costs
set_seeds(SEED, cfg.repro.deterministic)
torch.set_num_threads(2)
optuna.logging.set_verbosity(optuna.logging.WARNING)
rng = np.random.default_rng(0)
CLASSES = np.array([-1.0, 0.0, 1.0])
SEQ = 20


def sh(pos, close):
    return sharpe(backtest_positions(pos.astype("float64"), close, costs).net_returns)


def shift_pct(pos, close, n=100):
    a, m = pos.to_numpy(), len(pos)
    act = sh(pos, close)
    sims = [sh(pd.Series(np.roll(a, int(rng.integers(21, m - 21))), index=pos.index), close) for _ in range(n)]
    return float((np.array(sims) < act).mean())


def lgbm(params=None):
    p = {**GBM, "n_jobs": 2, "random_state": SEED, **(params or {})}
    return LGBMClassifier(**p)


def fit_tuned(Xtr, ytr):
    n = len(Xtr)
    cut = int(n * 0.8)
    Xa, ya, Xv, yv = Xtr.iloc[: cut - 21], ytr.iloc[: cut - 21], Xtr.iloc[cut:], ytr.iloc[cut:]

    def obj(trial):
        p = dict(num_leaves=trial.suggest_int("num_leaves", 4, 63, log=True),
                 learning_rate=trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
                 n_estimators=trial.suggest_int("n_estimators", 50, 600, log=True),
                 min_child_samples=trial.suggest_int("min_child_samples", 10, 200, log=True),
                 colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 1.0),
                 reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 30, log=True))
        m = lgbm(p).fit(Xa, ya)
        return log_loss(yv, m.predict_proba(Xv), labels=CLASSES)

    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(obj, n_trials=20)
    return lgbm(st.best_params).fit(Xtr, ytr), st.best_params


class SeqNet(torch.nn.Module):
    def __init__(self, nf, kind):
        super().__init__()
        self.kind = kind
        if kind == "lstm":
            self.enc = torch.nn.LSTM(nf, 32, batch_first=True)
        else:
            self.inp = torch.nn.Linear(nf, 32)
            self.pos = torch.nn.Parameter(torch.zeros(1, SEQ, 32))
            layer = torch.nn.TransformerEncoderLayer(32, 4, 64, dropout=0.1, batch_first=True)
            self.enc = torch.nn.TransformerEncoder(layer, 2)
        self.drop = torch.nn.Dropout(0.2)
        self.head = torch.nn.Linear(32, 3)

    def forward(self, x):
        if self.kind == "lstm":
            h = self.enc(x)[0][:, -1]
        else:
            h = self.enc(self.inp(x) + self.pos)[:, -1]
        return self.head(self.drop(h))


def seq_windows(Z, idx):
    return np.stack([Z[i - SEQ + 1: i + 1] for i in idx]).astype("float32")


def fit_predict_seq(kind, Xall, y, tr_pos, te_pos):
    """Xall: full feature matrix (rows = days); tr/te positions into it. Scaling on train rows."""
    torch.manual_seed(SEED)
    mu, sd = Xall.iloc[tr_pos].mean(), Xall.iloc[tr_pos].std().replace(0, 1)
    Z = ((Xall - mu) / sd).clip(-5, 5).fillna(0.0).to_numpy()
    tr_pos = tr_pos[tr_pos >= SEQ - 1]
    yi = np.searchsorted(CLASSES, y.iloc[tr_pos].to_numpy())
    cut = int(len(tr_pos) * 0.85)
    tr_a, tr_v = tr_pos[: cut - 21], tr_pos[cut:]
    Xa, Xv = torch.tensor(seq_windows(Z, tr_a)), torch.tensor(seq_windows(Z, tr_v))
    ya, yv = torch.tensor(yi[: cut - 21]), torch.tensor(yi[cut:])
    w = torch.tensor(len(ya) / (3 * np.bincount(ya.numpy(), minlength=3).clip(1)), dtype=torch.float32)
    net = SeqNet(Z.shape[1], kind)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = torch.nn.CrossEntropyLoss(weight=w)
    best, best_state, bad = 1e9, None, 0
    for ep in range(40):
        net.train()
        perm = torch.randperm(len(ya))
        for b in range(0, len(ya), 64):
            j = perm[b: b + 64]
            opt.zero_grad()
            lossf(net(Xa[j]), ya[j]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = lossf(net(Xv), yv).item()
        if vl < best - 1e-4:
            best, best_state, bad = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 5:
                break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        return torch.softmax(net(torch.tensor(seq_windows(Z, te_pos))), -1).numpy()


rows, tuned_params = [], []
t0 = time.time()
TICKERS = sys.argv[4].split(",") if len(sys.argv) > 4 else list(cfg.data.tickers)
for tk in TICKERS:
    df = cache.load_df(paths.PROCESSED / "full" / f"{tk}.parquet")
    fcols = feature_columns(df)
    data = df.dropna(subset=["label_short"])
    close = data["px_close"]
    P = {m: [] for m in MODELS}
    for fold in walk_forward_folds(len(data), wf):
        train, test = fold.slice(data)
        fc = covered(train, fcols)
        Xtr, ytr, Xte = train[fc], train["label_short"], test[fc]
        for m in MODELS:
            if m == "lgbm":
                pr = lgbm().fit(Xtr, ytr).predict_proba(Xte)
            elif m == "lgbm_tuned":
                mod, bp = fit_tuned(Xtr, ytr)
                tuned_params.append({"ticker": tk, **bp})
                pr = mod.predict_proba(Xte)
            elif m == "rf":
                rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=30, max_features="sqrt",
                                            class_weight="balanced", n_jobs=2, random_state=SEED)
                pr = rf.fit(Xtr.fillna(Xtr.median()), ytr).predict_proba(Xte.fillna(Xtr.median()))
            else:
                pr = fit_predict_seq(m, data[fc], data["label_short"], np.asarray(fold.train_idx), np.asarray(fold.test_idx))
            P[m].append(pd.DataFrame(pr, index=test.index, columns=["p_down", "p_neu", "p_up"]))
    for m in MODELS:
        pr = pd.concat(P[m])
        pr = pr[~pr.index.duplicated()]
        y = data["label_short"].reindex(pr.index)
        pos = pr["p_up"] > pr["p_down"]
        c = close.reindex(pr.index)
        rows.append({"ticker": tk, "model": m, "auc_up": float(roc_auc_score((y == 1).astype(int), pr["p_up"])),
                     "sharpe": sh(pos, c), "exposure": float(pos.mean()), "shift_pct": shift_pct(pos, c)})
        print(tk, m, {k: round(v, 3) for k, v in rows[-1].items() if isinstance(v, float)}, f"t={time.time()-t0:.0f}s", flush=True)

t = pd.DataFrame(rows)
summary = t.drop(columns="ticker").groupby("model").mean().to_dict(orient="index")
from scipy.stats import wilcoxon
base = t[t.model == "lgbm"].set_index("ticker")
for m in MODELS:
    if m == "lgbm":
        continue
    o = t[t.model == m].set_index("ticker")
    for k in ("auc_up", "sharpe"):
        d = (o[k] - base[k]).to_numpy()
        summary[m][f"{k}_vs_lgbm_diff"] = float(d.mean())
        summary[m][f"{k}_vs_lgbm_p"] = float(wilcoxon(d).pvalue)
        summary[m][f"{k}_vs_lgbm_better_on"] = int((d > 0).sum())
OUT.write_text(json.dumps({"seed": SEED, "summary": summary, "rows": rows, "tuned_params": tuned_params}, indent=1))
print(json.dumps(summary, indent=1))
