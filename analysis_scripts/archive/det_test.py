"""Read-only: evolve the first walk-forward fold of AAPL once; print rule + train fitness."""
import sys
from pathlib import Path

from hybrid import paths
from hybrid.backtest.walkforward import walk_forward_folds
from hybrid.config import load_config
from hybrid.data import cache
from hybrid.experiments.runner import gp_features
from hybrid.gp.evolve import evolve_rule

cfg = load_config()
wf = cfg.backtest.walkforward.model_copy(update={"test_size": 252, "step": 252})
gcfg = cfg.gp.model_copy(update={"population": 60, "generations": 15, "n_seeds": 1})
df = cache.load_df(paths.PROCESSED / "full" / "AAPL.parquet")
data = df.dropna(subset=["label_short"])
f = next(iter(walk_forward_folds(len(data), wf)))
tr, _ = f.slice(data)
g = gp_features(df)
rule, info = evolve_rule(tr[g + ["px_close"]], tr["px_close"], g, gcfg, cfg.backtest.costs, seed=42)
print(sys.argv[1] if len(sys.argv) > 1 else "", info["train_fitness"], str(rule.expr)[:150] if hasattr(rule, "expr") else rule)
