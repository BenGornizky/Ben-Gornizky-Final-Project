"""Evolve interpretable trading rules with DEAP strongly-typed GP.

Bloat control (the "GP overfits" defense) is enforced three ways:
1. a hard **staticLimit** on tree height (``gp.max_depth``),
2. a **parsimony penalty** in the fitness (subtract coef * node_count),
3. **double-tournament** selection (fitness + size), which prefers smaller equally-fit trees.

Overfitting discipline: rules are evolved on the TRAIN window only; the champion is then
evaluated out-of-sample by the caller. Running multiple seeds and reporting the spread
guards against a single lucky run.
"""
from __future__ import annotations

import operator
import random
import warnings
from contextlib import contextmanager

import numpy as np
import pandas as pd
from deap import algorithms, base, creator, gp, tools


@contextmanager
def _quiet_numerics():
    """Silence protected-op noise (div-by-zero/overflow) while GP explores degenerate trees.

    These are expected: _protected_div guards the result, but numpy still evaluates the
    raw division before masking. Suppressing keeps the run output readable.
    """
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        yield

from ..config import CostsConfig, GPConfig
from .fitness import strategy_performance
from .primitives import build_pset
from .rule import TradingRule, compile_rule, standardization_stats


def _ensure_creator() -> None:
    # DEAP registers creator classes on a module global; create once per process.
    if not hasattr(creator, "FitnessMaxGP"):
        creator.create("FitnessMaxGP", base.Fitness, weights=(1.0,))
    if not hasattr(creator, "IndividualGP"):
        creator.create("IndividualGP", gp.PrimitiveTree, fitness=creator.FitnessMaxGP)


def evolve_rule(
    X_train: pd.DataFrame,
    close_train: pd.Series,
    features: list[str],
    gp_cfg: GPConfig,
    costs: CostsConfig,
    seed: int = 42,
) -> tuple[TradingRule, dict]:
    """Evolve one rule on the training window. Returns (champion_rule, info)."""
    if gp_cfg.multiobjective:
        raise NotImplementedError("gp.multiobjective (NSGA-II) is not implemented")
    random.seed(seed)
    np.random.seed(seed)
    _ensure_creator()
    pset = build_pset(features)

    means, stds = standardization_stats(X_train, features)
    z = (X_train[features].to_numpy(dtype="float64") - means) / stds
    z = np.nan_to_num(z)
    cols = [z[:, i] for i in range(len(features))]
    close_arr = close_train

    toolbox = base.Toolbox()
    toolbox.register("expr", gp.genHalfAndHalf, pset=pset, min_=1, max_=3)
    toolbox.register("individual", tools.initIterate, creator.IndividualGP, toolbox.expr)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("compile", gp.compile, pset=pset)

    def evaluate(ind):
        func = toolbox.compile(expr=ind)
        out = np.broadcast_to(np.asarray(func(*cols)), (len(close_arr),)).astype("float64")
        sig = pd.Series(np.nan_to_num(out), index=close_arr.index)
        perf = strategy_performance(sig, close_arr, costs, gp_cfg.fitness_metric)
        return (perf - gp_cfg.parsimony_coef * len(ind),)

    toolbox.register("evaluate", evaluate)
    toolbox.register(
        "select",
        tools.selDoubleTournament,
        fitness_size=gp_cfg.tournament_size,
        parsimony_size=1.4,
        fitness_first=True,
    )
    toolbox.register("mate", gp.cxOnePoint)
    toolbox.register("expr_mut", gp.genFull, min_=0, max_=2)
    toolbox.register("mutate", gp.mutUniform, expr=toolbox.expr_mut, pset=pset)
    height = operator.attrgetter("height")
    toolbox.decorate("mate", gp.staticLimit(key=height, max_value=gp_cfg.max_depth))
    toolbox.decorate("mutate", gp.staticLimit(key=height, max_value=gp_cfg.max_depth))

    pop = toolbox.population(n=gp_cfg.population)
    hof = tools.HallOfFame(1)
    stats = tools.Statistics(lambda ind: ind.fitness.values[0])
    stats.register("max", np.max)
    stats.register("avg", np.mean)

    with _quiet_numerics():
        algorithms.eaSimple(
            pop,
            toolbox,
            cxpb=gp_cfg.crossover_prob,
            mutpb=gp_cfg.mutation_prob,
            ngen=gp_cfg.generations,
            stats=stats,
            halloffame=hof,
            verbose=False,
        )

    champion = hof[0]
    rule = compile_rule(champion, pset, features, means, stds)
    return rule, {"seed": seed, "train_fitness": float(champion.fitness.values[0])}


def evolve_rule_multiseed(
    X_train: pd.DataFrame,
    close_train: pd.Series,
    features: list[str],
    gp_cfg: GPConfig,
    costs: CostsConfig,
    base_seed: int = 42,
) -> tuple[TradingRule, list[dict]]:
    """Run ``n_seeds`` evolutions; return the best-by-train-fitness rule + all seed infos.

    Reporting the spread across seeds (not just the winner) is the honest way to show the
    result isn't a lucky single run.
    """
    best_rule: TradingRule | None = None
    best_fit = -np.inf
    infos: list[dict] = []
    for i in range(max(1, gp_cfg.n_seeds)):
        rule, info = evolve_rule(X_train, close_train, features, gp_cfg, costs, seed=base_seed + i)
        infos.append({**info, "expr": rule.expr, "size": rule.size})
        if info["train_fitness"] > best_fit:
            best_fit, best_rule = info["train_fitness"], rule
    return best_rule, infos
