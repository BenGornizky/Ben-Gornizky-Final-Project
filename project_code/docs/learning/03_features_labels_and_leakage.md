# 03 · Features, labels, and the no-lookahead proof

> Defense-critical. If you understand *one* thing deeply for the defense, make it this:
> **why your pipeline cannot see the future, and how you proved it.**

## 1. Features (predictors)

Built in `features/technical.py` from OHLCV, then extended in `features/merge.py`.

**Stationary by design.** We don't feed raw indicators; we transform them to scale-free
forms so they mean the same thing across tickers and years — and so the GP can later
evolve *readable* rules:

| Raw | Feature we use | Why |
|-----|----------------|-----|
| SMA(50) | `close_to_sma_50 = close/SMA - 1` | "5% below its average" travels; "SMA=148.2" doesn't |
| Bollinger bands | `bb_pctb` (%B), `bb_width` | position within band + volatility, both scale-free |
| ATR | `atr_pct = ATR/close` | volatility as a fraction of price |
| MACD | `macd_hist_norm`, `macd_diff_norm` | divided by price -> comparable |
| RSI, ADX | used as-is | already bounded (0–100) |

Plus 1-day return (`ret_1`), relative volume (`vol_rel`), **lagged copies** (`_lag1..5`)
for temporal context, and **rolling** mean/std of returns (`ret_mean_*`, `ret_std_*`).
With sentiment merged in you get ~126 features per ticker; without it, ~66 (that 60-feature
gap is exactly what the ablation study measures).

## 2. Labels (targets)

Built in `labeling/labels.py`. Two horizons: short = 5 trading days, medium = 21.

- **Continuous target** `fwd_{h}`: the h-day forward return, `close_{t+h}/close_t - 1`.
- **Directional target** `label_{h}` ∈ {−1, 0, +1} via a **volatility-scaled neutral band**:

  ```
  theta_t = k · sigma_daily(t) · sqrt(h)          # k = 0.5 by default
  label = +1 if fwd > theta_t ; −1 if fwd < −theta_t ; else 0 (neutral)
  ```

Why a vol-scaled band and not a flat ±1%? A flat band labels almost everything "up/down"
in calm periods and "neutral" in crashes — garbage class balance. Scaling the band by
recent volatility keeps the three classes meaningful in every regime. The threshold uses
only *trailing* volatility (causal), so it is defensible; only the *direction* looks at the
future — which is fine, because a label is *supposed* to.

The last `h` rows have no future and are therefore `NaN` — **dropped at train time, never
imputed.** Guessing a label would be leakage of a different kind.

## 3. The leakage discipline (what examiners attack)

Every predictor at day *t* uses only data up to and including *t*:
- indicators use trailing windows,
- lagged features are `shift(k)` (strictly past),
- rolling stats are trailing,
- **sentiment is forward-filled only** onto trading days (`data/calendar.align_daily`) — a
  reading is carried *forward*, never back-filled from the future.

## 4. How we *prove* it (tests/test_no_lookahead.py)

Two tests make this airtight:

1. **Truncation invariance.** Compute the feature row at day *t* from the full history,
   then recompute it from history *truncated at t*. They must be identical. If any feature
   had peeked at *t+1*, truncating would change the row and the test fails.

2. **Positive control.** The *labels* are forward-looking, so truncating at *t* turns a
   defined label into `NaN`. This test asserts exactly that — proving the truncation test
   can actually *detect* future-dependence and isn't passing vacuously.

Run it:

```bash
uv run pytest tests/test_no_lookahead.py -v
```

In the defense, if asked "how do you know there's no lookahead?", don't hand-wave — say:
*"I have a test that recomputes each feature on truncated history and asserts equality, plus
a positive control on the labels. Here it is."* That answer ends the line of questioning.

## 5. Fold-aware scaling (features/scaling.py)

Standardisation is fit on the **training fold only** and applied to test — never fit on the
whole series, which would bleed test-period statistics into training. Enforced by
`tests/test_scaling.py`. In the walk-forward loop (P3) this preprocessor is re-fit inside
every fold.
