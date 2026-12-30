"""A compiled, serializable trading rule evolved by GP.

A ``TradingRule`` bundles everything needed to apply an evolved tree to new data
*without leakage*: the compiled boolean function, the feature order, and the
**train-fold** standardization stats (mean/std) used to z-score inputs. Applying it to
a test fold standardizes with the stored (train) stats, so the future never leaks in.

``to_infix`` renders the tree as a readable condition — the artifact you show the
committee ("go long when RSI is above normal AND the VIX is calm").
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from deap import gp

_INFIX = {
    "gt": "({} > {})",
    "lt": "({} < {})",
    "and_": "({} AND {})",
    "or_": "({} OR {})",
    "not_": "NOT({})",
    "add": "({} + {})",
    "sub": "({} - {})",
    "mul": "({} * {})",
    "div": "({} / {})",
}


def to_infix(individual) -> str:
    """Render a DEAP individual as an infix condition string."""
    tokens = list(individual)
    pos = 0

    def rec() -> str:
        nonlocal pos
        node = tokens[pos]
        pos += 1
        if node.arity == 0:  # terminal: feature name or constant value
            return node.format()
        args = [rec() for _ in range(node.arity)]
        fmt = _INFIX.get(node.name)
        return fmt.format(*args) if fmt else f"{node.name}({', '.join(args)})"

    return rec()


@dataclass
class TradingRule:
    features: list[str]
    means: np.ndarray
    stds: np.ndarray
    expr: str          # infix, human-readable
    prefix: str        # DEAP lisp form (exact, re-parseable)
    size: int          # node count (complexity)
    depth: int
    _func: object      # compiled callable(*standardized_feature_arrays) -> bool array

    def signal(self, X: pd.DataFrame) -> pd.Series:
        """Boolean rule -> long/flat position series (1.0/0.0), standardizing with train stats."""
        z = (X[self.features].to_numpy(dtype="float64") - self.means) / self.stds
        args = [z[:, i] for i in range(len(self.features))]
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", category=RuntimeWarning)  # protected-div noise
            out = self._func(*args)
        out = np.broadcast_to(np.asarray(out), (len(X),))  # handle degenerate scalar trees
        return pd.Series(np.nan_to_num(out).astype("float64"), index=X.index)


def standardization_stats(X_train: pd.DataFrame, features: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Train-fold mean/std for z-scoring GP inputs.

    A column that is all-NaN in this train slice gets mean 0 / std 1. Caution: it is 0
    in training but its raw values pass through in a later test slice, so such columns
    must not be offered as GP terminals; the runner drops features whose train-fold
    coverage is below ``MIN_TRAIN_COVERAGE`` (e.g. Fear & Greed before 2021).
    """
    sub = X_train[features].to_numpy(dtype="float64")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # all-NaN column
        means = np.nanmean(sub, axis=0)
        stds = np.nanstd(sub, axis=0)
    means = np.nan_to_num(means, nan=0.0)
    stds = np.where(np.isnan(stds) | (stds < 1e-9), 1.0, stds)
    return means, stds


def compile_rule(
    individual, pset, features: list[str], means: np.ndarray, stds: np.ndarray
) -> TradingRule:
    func = gp.compile(individual, pset)
    return TradingRule(
        features=list(features),
        means=means,
        stds=stds,
        expr=to_infix(individual),
        prefix=str(individual),
        size=len(individual),
        depth=individual.height,
        _func=func,
    )
