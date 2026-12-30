# 06 · The hybrid — combining ML and GP

> This is where the thesis's central claim lives: that ML + GP together beat either alone.
> Know the three modes and, above all, how the result is made *falsifiable*.

## 1. The idea

- **ML (LightGBM)** is accurate but opaque — it outputs `P(up)`.
- **GP** is transparent but simpler — it outputs a readable boolean rule.

The hybrid fuses them. `hybrid/combiner.py` offers three config-selectable modes
(`configs/hybrid.yaml`, `mode:`):

| Mode | Position rule | Interpretability | Use |
|------|---------------|------------------|-----|
| **filter** (default) | long only if `P(up) > θ` **AND** GP rule agrees | highest — GP is a readable gate | headline hybrid |
| **ensemble** | threshold a convex blend `w·P(up) + (1−w)·GP` | medium | when GP adds a soft tilt |
| **feature** (stacking) | GP signal added as an extra ML input at train time | lowest | maximise accuracy |

**Filter** is the primary mode because it's the most defensible: the GP rule becomes an
*interpretable risk gate* on top of the ML model. You can literally tell the committee
"we take the model's long only when it also passes this rule: `…`".

## 2. How it's evaluated (`experiments/runner.py`)

`walk_forward_ml_gp` trains BOTH an ML model and a GP rule **on each fold's train slice**
(identical folds, identical embargo), then predicts that fold's embargoed test slice.
`evaluate_ml_gp_hybrid` then backtests four strategies on the same out-of-sample window:

```
ml_only  •  gp_only  •  hybrid_<mode>  •  buy_hold
```

## 3. Falsifiability — the point that earns marks

The hybrid claim is only meaningful if it can fail. So we **always report all four**
side by side, net of costs. The claim "the hybrid helps" is supported only if:

```
hybrid  >  ml_only   AND   hybrid  >  buy_hold      (net of costs, out-of-sample)
```

If it doesn't hold, we say so. On liquid US large-caps over a strong bull decade,
buy-and-hold is a *very* hard baseline — a rigorous "the hybrid did not beat buy-and-hold
net of costs, and here is why" is a legitimate, defensible result. Manufacturing
outperformance is not. This honesty is itself a contribution and pre-empts the examiner's
sharpest question.

## 4. Where interpretability actually pays off

In **filter** mode the GP rule is not just decoration — it changes the trades and you can
read exactly why a trade was skipped ("model was bullish but the VIX-fear gate blocked
it"). That's the practical, human-in-the-loop value the proposal promised: a white-box
constraint on a black-box predictor.

## 5. Defense one-liner

> *"The ML model gives a probability; the GP rule gives a readable condition. In the
> primary (filter) hybrid we act only when both agree, so every trade is explainable. We
> report ML-only, GP-only, hybrid, and buy-and-hold on the same out-of-sample window net
> of costs — so the hybrid's contribution is measurable and falsifiable, not assumed."*
