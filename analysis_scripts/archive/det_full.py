import sys
from hybrid import paths
from hybrid.config import load_config, set_seeds
from hybrid.data import cache
from hybrid.experiments.runner import evaluate_ml_gp_hybrid, walk_forward_ml_gp
from hybrid.models.gbm import make_gbm
cfg = load_config()
wf = cfg.backtest.walkforward.model_copy(update={"test_size": 252, "step": 252})
df = cache.load_df(paths.PROCESSED / "full" / "AAPL.parquet")
set_seeds(42, True)
c = cfg.model_copy(deep=True)
c.gp = c.gp.model_copy(update={"population": 60, "generations": 15, "n_seeds": 1})
c.backtest = c.backtest.model_copy(update={"walkforward": wf})
p, g, rules = walk_forward_ml_gp(df, lambda s: make_gbm(seed=s), c, "label_short")
m = evaluate_ml_gp_hybrid(df, p, g, c)
print("RUN", sys.argv[1], {k: round(m[k]["sharpe"], 3) for k in ("ml_only", "gp_only", "hybrid_filter", "buy_hold")})
print("RULES", sys.argv[1], [str(r[0])[:60] if isinstance(r, (tuple, list)) else str(r)[:60] for r in rules][-3:])
