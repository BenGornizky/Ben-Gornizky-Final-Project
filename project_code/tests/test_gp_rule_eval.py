"""P4 tests: GP grammar compiles, rules evaluate correctly and causally, evolution runs."""
from __future__ import annotations

import numpy as np
import pandas as pd
from deap import gp

from hybrid.config import CostsConfig, GPConfig
from hybrid.gp.evolve import evolve_rule
from hybrid.gp.primitives import build_pset
from hybrid.gp.rule import compile_rule, standardization_stats


def test_pset_compiles_and_vectorizes():
    pset = build_pset(["a", "b", "c"])
    expr = gp.PrimitiveTree.from_string("gt(a, b)", pset)
    func = gp.compile(expr, pset)
    out = func(np.array([1.0, 2.0, 3.0]), np.array([0.0, 5.0, 1.0]), np.zeros(3))
    assert list(np.asarray(out)) == [True, False, True]


def test_rule_signal_is_causal_and_uses_train_stats():
    pset = build_pset(["x", "y"])
    X_train = pd.DataFrame({"x": [0.0, 1, 2, 3, 4], "y": [10.0] * 5})
    means, stds = standardization_stats(X_train, ["x", "y"])
    # rule: x_z > y_z  (y is constant -> y_z == 0, so this is "x above its train mean")
    expr = gp.PrimitiveTree.from_string("gt(x, y)", pset)
    rule = compile_rule(expr, pset, ["x", "y"], means, stds)
    # Applying to NEW data standardizes with the stored TRAIN stats (no recompute).
    X_test = pd.DataFrame({"x": [10.0, -10.0], "y": [10.0, 10.0]})
    sig = rule.signal(X_test)
    assert sig.iloc[0] == 1.0  # x well above train mean -> long
    assert sig.iloc[1] == 0.0  # x below train mean -> flat


def test_evolution_runs_and_yields_boolean_signal():
    rng = np.random.default_rng(0)
    n = 400
    idx = pd.bdate_range("2018-01-01", periods=n)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, n))), index=idx)
    feats = ["f0", "f1", "f2"]
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=feats, index=idx)
    X["px_close"] = close
    cfg = GPConfig(population=12, generations=2, n_seeds=1, max_depth=3)
    rule, info = evolve_rule(X, close, feats, cfg, CostsConfig(), seed=1)
    assert rule.size >= 1 and rule.depth <= 3
    sig = rule.signal(X)
    assert set(np.unique(sig.to_numpy())).issubset({0.0, 1.0})
    assert "train_fitness" in info
