# 05 · Genetic Programming — evolving interpretable trading rules

> This is the project's distinctive contribution and the part examiners find most
> interesting. Be ready to explain *why GP*, *how it can't cheat*, and *what a rule means*.

## 1. Why GP at all? (the "white box" argument)

An ML model (LightGBM) is a strong but opaque predictor — 300 trees you can't read.
Genetic Programming evolves a **single, human-readable rule** instead:

```
(di_diff > (sent_vix_z - ...))      # a real evolved AAPL rule
```

You can recite that to the committee and a trader can act on it. The thesis claim is
that combining the two — ML's accuracy with GP's transparency — beats either alone.
GP is the "interpretable" half of "hybrid ML + GP".

## 2. Strongly-typed grammar (`gp/primitives.py`)

We use **strongly-typed** GP so the evolved tree is forced into the shape of a *rule*,
not an arbitrary formula. Types `Real` and `Boolean`, with a `Boolean` root:

```
Real terminals  = z-scored features (RSI, MACD, VIX, Fear&Greed, ...) + threshold constants
Real  x Real -> Real     : add, sub, mul, div(protected)
Real  x Real -> Boolean  : gt, lt          (a quantity becomes a condition)
Bool  x Bool -> Boolean  : and_, or_        (conditions combine)
Bool         -> Boolean  : not_
ROOT = Boolean  ->  True = go long, False = stay flat
```

Two design choices worth defending:
- **Features are z-scored** (per training fold), so a threshold like `> 1.2` means "1.2
  standard deviations above normal" and is comparable across features. Rules read in
  plain language.
- **`Boolean` terminals `TRUE`/`FALSE`** exist so tree generation can always terminate a
  Boolean branch. Constant rules are legal but die out — a constant signal earns ~0
  risk-adjusted return.

Operators are **vectorized** (numpy), so evaluating a rule over 10 years of data — which
the fitness function does thousands of times — is one array pass, not a Python loop.

## 3. Fitness = risk-adjusted return − complexity (`gp/fitness.py`, `gp/evolve.py`)

A rule's fitness is the **Sharpe** (or Sortino) of the strategy it implies **on the
training window**, net of costs, computed through the *same backtest engine the ML uses*
— so GP and ML are judged identically. Then we subtract a parsimony penalty:

```
fitness = Sharpe_train  −  parsimony_coef × node_count
```

## 4. Overfitting & bloat control (the defense's favourite attack)

GP screens thousands of rule hypotheses, so it *will* overfit if unchecked. Three defenses:

1. **staticLimit** — a hard cap on tree height (`gp.max_depth`); crossover/mutation that
   would exceed it are rejected.
2. **Parsimony penalty** in the fitness (above).
3. **Double-tournament selection** — selects on fitness *and* size, preferring the smaller
   of two equally-fit trees.

And the discipline that matters most: **rules evolve on the train window only**; the
champion is evaluated out-of-sample by the walk-forward runner. Running **multiple seeds**
and reporting the spread (`evolve_rule_multiseed`) guards against a single lucky run —
report the distribution, not just the winner.

> Suggested significance check for the thesis: a **permutation / reality-check test** —
> compare the champion's OOS Sharpe to the distribution obtained on block-shuffled returns.
> If it isn't clearly above that null, say so.

## 5. How a rule is applied without leakage (`gp/rule.py`)

A `TradingRule` stores the compiled function **and the train-fold mean/std**. Applying it
to a test fold standardizes with those stored (train) statistics — never recomputed on
test — so the future can't leak in. `to_infix` renders the readable form; `prefix` keeps
the exact re-parseable tree.

## 6. Compute notes

GP fitness = a backtest per individual, so cost scales with population × generations ×
folds × tickers. It's CPU-bound but the vectorized backtest is fast (~ms). Keep the demo
modest (`--population 80 --generations 20`); scale up for the final run. It never needs a
GPU.

## 7. Defense one-liners

- *"Why GP?"* — to get a rule a human can read and a trader can act on; the ML half
  supplies accuracy, the GP half supplies transparency.
- *"Doesn't GP overfit?"* — depth cap, parsimony penalty, double-tournament, train-only
  evolution, out-of-sample evaluation, and multi-seed reporting.
- *"What does this rule mean?"* — read the infix form; each feature is in σ-units, so
  `gt(rsi_14, 1.2)` = "RSI more than ~1.2σ above its recent normal".
