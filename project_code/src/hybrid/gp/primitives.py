"""Strongly-typed GP grammar for interpretable trading rules (DEAP).

We use *strongly-typed* GP so the evolved tree is forced into the shape of a readable
rule, not an arbitrary formula:

    Real  terminals = standardized features (RSI, MACD, VIX, ...) + threshold constants
    Real  x Real  -> Real     : add, sub, mul, div   (build comparable quantities)
    Real  x Real  -> Boolean  : gt, lt               (turn quantities into conditions)
    Bool  x Bool  -> Boolean  : and_, or_            (combine conditions)
    Bool          -> Boolean  : not_
    ROOT type = Boolean       : True => go long, False => stay flat

Because the root is Boolean, every individual reads as a logical rule such as
``and_(gt(rsi_14, -1.2), lt(sent_vix_z, 0.5))`` -> "RSI above ~normal AND VIX calm".

Operators are vectorized (numpy) so a rule evaluates over an entire price history in
one shot — which makes the fitness backtest fast.
"""
from __future__ import annotations

import operator
import random

import numpy as np
from deap import gp


# Distinct type tags for strongly-typed GP (avoid bool<->int subclass ambiguity).
class Real:
    pass


class Boolean:
    pass


def _protected_div(a, b):
    b = np.asarray(b, dtype="float64")
    return np.where(np.abs(b) < 1e-9, 1.0, np.asarray(a, dtype="float64") / np.where(b == 0, 1.0, b))


def _gt(a, b):
    return np.asarray(a) > np.asarray(b)


def _lt(a, b):
    return np.asarray(a) < np.asarray(b)


def _and(a, b):
    return np.logical_and(a, b)


def _or(a, b):
    return np.logical_or(a, b)


def _not(a):
    return np.logical_not(a)


def _rand_threshold() -> float:
    """Ephemeral threshold in standard-deviation units (features are z-scored).

    A named module function (not a lambda) so DEAP can pickle it — needed if the
    population is ever serialized (e.g. multiprocessing) and silences a warning.
    """
    return round(random.uniform(-2.5, 2.5), 2)


# cache psets by feature-set so DEAP's ephemeral-constant registration isn't repeated
_PSET_CACHE: dict[tuple[str, ...], gp.PrimitiveSetTyped] = {}


def build_pset(feature_names: list[str]) -> gp.PrimitiveSetTyped:
    key = tuple(feature_names)
    if key in _PSET_CACHE:
        return _PSET_CACHE[key]

    pset = gp.PrimitiveSetTyped("MAIN", [Real] * len(feature_names), Boolean)
    pset.renameArguments(**{f"ARG{i}": name for i, name in enumerate(feature_names)})

    # Real -> Real
    pset.addPrimitive(operator.add, [Real, Real], Real, name="add")
    pset.addPrimitive(operator.sub, [Real, Real], Real, name="sub")
    pset.addPrimitive(operator.mul, [Real, Real], Real, name="mul")
    pset.addPrimitive(_protected_div, [Real, Real], Real, name="div")
    # Real x Real -> Boolean
    pset.addPrimitive(_gt, [Real, Real], Boolean, name="gt")
    pset.addPrimitive(_lt, [Real, Real], Boolean, name="lt")
    # Boolean logic
    pset.addPrimitive(_and, [Boolean, Boolean], Boolean, name="and_")
    pset.addPrimitive(_or, [Boolean, Boolean], Boolean, name="or_")
    pset.addPrimitive(_not, [Boolean], Boolean, name="not_")
    # threshold constants, in standard-deviation units (features are z-scored)
    # unique ephemeral name per feature-set so re-registration never collides
    ecname = f"thr_{abs(hash(key)) % 10_000}"
    pset.addEphemeralConstant(ecname, _rand_threshold, Real)

    # Boolean terminals: strongly-typed GP needs a leaf of every return type so tree
    # generation can always terminate a Boolean branch at max depth. Degenerate
    # constant rules (just TRUE/FALSE) survive only if fitness+parsimony let them —
    # they won't, since a constant signal earns ~0 risk-adjusted return.
    pset.addTerminal(True, Boolean, name="TRUE")
    pset.addTerminal(False, Boolean, name="FALSE")

    _PSET_CACHE[key] = pset
    return pset
