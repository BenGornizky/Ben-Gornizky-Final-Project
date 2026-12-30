"""[extra features: argv[3] = comma-separated dirs with <TICKER>.parquet (e.g. FinBERT news, attention/social);
 all their columns are added to ML; argv[4] = comma-separated extra GP terminals]
[v3: per-fold feature coverage filter, as in the corrected runner] Walk-forward run that SAVES out-of-sample class probabilities and GP signals,
so decision-threshold and execution-lag variants can be evaluated offline.
Same folds/models/GP as the handover's runner (walk_forward_ml_gp), only the outputs differ.
"""
import pickle
import sys
import time
from pathlib import Path

import pandas as pd

from hybrid import paths
from hybrid.backtest.walkforward import concat_oos, walk_forward_folds
from hybrid.config import load_config, set_seeds
from hybrid.data import cache
from hybrid.experiments.runner import covered, gp_features
from hybrid.features.merge import feature_columns
from hybrid.gp.evolve import evolve_rule
from hybrid.models.gbm import make_gbm

OUT = Path(sys.argv[1])
SEEDS = [int(s) for s in sys.argv[2].split(",")]
DIRS = [Path(d) for d in sys.argv[3].split(",")]
GP_EXTRA = sys.argv[4].split(",") if len(sys.argv) > 4 and sys.argv[4] else []
OUT.mkdir(parents=True, exist_ok=True)

base = load_config()
base.gp = base.gp.model_copy(update={"population": 60, "generations": 15, "n_seeds": 1})
wf = base.backtest.walkforward.model_copy(update={"test_size": 252, "step": 252})
base.backtest = base.backtest.model_copy(update={"walkforward": wf})

store = {}
t0 = time.time()
for seed in SEEDS:
    cfg = base.model_copy(deep=True)
    cfg.repro = cfg.repro.model_copy(update={"seed": seed})
    set_seeds(seed, cfg.repro.deterministic)
    for tk in cfg.data.tickers:
        df = cache.load_df(paths.PROCESSED / "full" / f"{tk}.parquet")
        for D in DIRS:
            if (D / f"{tk}.parquet").exists():
                nf = pd.read_parquet(D / f"{tk}.parquet")
                nf.index = pd.DatetimeIndex(nf.index)
                df = df.join(nf.reindex(pd.DatetimeIndex(df.index).normalize()).set_axis(df.index))
        target = "label_short"
        fcols, gfeats = feature_columns(df), gp_features(df) + [c for c in GP_EXTRA if c in df.columns]
        data = df.dropna(subset=[target])
        prob_pieces, gp_pieces, rules = [], [], []
        for fold in walk_forward_folds(len(data), cfg.backtest.walkforward):
            train, test = fold.slice(data)
            fc, gf = covered(train, fcols), covered(train, gfeats)
            m = make_gbm(seed=cfg.repro.seed)
            m.fit(train[fc], train[target])
            pr = m.predict_proba(test[fc])
            prob_pieces.append(pd.DataFrame(pr, index=test.index, columns=["p_down", "p_neu", "p_up"]))
            rule, _ = evolve_rule(train[gf + ["px_close"]], train["px_close"], gf,
                                  cfg.gp, cfg.backtest.costs, seed=cfg.repro.seed)
            gp_pieces.append(rule.signal(test))
            rules.append((rule.expr, rule.depth, rule.size, len(fc), "sent_fear_greed" in gf, [c for c in GP_EXTRA if c in gf]))
        proba = pd.concat(prob_pieces)
        proba = proba[~proba.index.duplicated(keep="first")].sort_index()
        gp_sig = concat_oos(gp_pieces)
        store[(seed, tk)] = {"proba": proba, "gp": gp_sig, "close": df["px_close"].reindex(proba.index),
                             "rules": rules}
        print(f"seed={seed} {tk} done t={time.time()-t0:.0f}s", flush=True)
    with open(OUT / "oos_store.pkl", "wb") as f:
        pickle.dump(store, f)
print("ALL DONE", flush=True)
