# 04 · Walk-forward validation & honest backtesting

> The other half of the defense's methodology story (with 03). If 03 proves a single
> feature can't see the future, this proves the *evaluation* can't either — and that
> the reported returns aren't a costless fantasy.

## 1. Why not k-fold cross-validation?

Standard k-fold shuffles rows and trains on some, tests on others — which means it
routinely **trains on the future to predict the past**. On a time series that is
catastrophic and inflates every metric. Any examiner who sees "5-fold CV" on a trading
model will pounce. We use **walk-forward** instead.

## 2. Walk-forward with an embargo (`backtest/walkforward.py`)

```
train ──────────────┐   embargo   ┌── test ──┐
[0 .............. E-1]   (gap g)    [S ...... )      S = E + g
slide forward by `step`, repeat
```

- **Train** on a block, **test** only on the *next* block — always predicting forward.
- **Expanding** window (train grows from day 0) or **rolling** (fixed trailing length).
- **Embargo gap** `g` between train and test, with `g >= max horizon`. Without it, a
  training label at the last train day looks `h` days ahead and would overlap the test
  window — subtle leakage. The embargo purges that boundary.

`tests/test_walkforward.py` asserts, for every fold, that `max(train) < min(test)` and
the gap `>= embargo`. Config validation additionally forces `embargo >= max horizon`.

Only the concatenated **out-of-sample** predictions (each fold predicting its own unseen
test block) are ever evaluated. Nothing is fit on the whole series.

> **Common misconception (worth pre-empting in the defense).** In an *expanding* window, a
> later fold's *training* set overlaps an *earlier* fold's *test* period — that period is
> now in the later fold's past. This is **not** leakage. The invariant that matters is that
> each fold trains strictly *before its own* test window (guaranteed by the embargo), and
> the OOS test blocks tile without overlap, so each date is predicted exactly once by a
> model that only saw its past. `tests/test_walkforward.py` asserts both facts explicitly.

## 3. The backtest charges real frictions (`backtest/engine.py`)

A prediction is not a profit. The vectorized engine turns a position signal into a
net-return series under three frictions examiners always probe:

1. **Execution lag** — a signal decided at the close of day *t* is *held* from *t+1*
   (`signal.shift(execution_lag)`). No trade fills at the price that generated it.
2. **Transaction costs** — commission + slippage (bps) charged on **turnover**
   (change in position), so a strategy that churns pays for it.
3. **Bounded positions** — long/flat by default (long/short optional).

`tests/test_backtest.py` proves the lag defers entry by one bar and that a churny
strategy earns strictly less once costs are on.

## 4. Metrics (`evaluation/returns.py`)

Hand-rolled and annualised (252 days) so each is defensible line by line:

- **Sharpe** — return per unit of total volatility.
- **Sortino** — return per unit of *downside* volatility (doesn't punish upside).
- **Max drawdown** — worst peak-to-trough; the pain metric.
- **CAGR**, **hit rate**, **total return**.

## 5. Baselines — the "so what?" test (`backtest/baselines.py`)

A strategy is only interesting relative to what you'd get for free:

| Baseline | Question it answers |
|----------|--------------------|
| **buy & hold** | Did all this modelling beat just owning the stock? |
| **persistence** | Did it beat naive "yesterday's direction"? |
| **random** (matched frequency) | Is the edge distinguishable from luck? |

**The hybrid must beat ML-only *and* buy-and-hold, net of costs, to support the thesis.**
If it doesn't, we report that honestly — a rigorous negative result (e.g. "on liquid
US large-caps 2013–2023, sentiment did not add net-of-cost value") is defensible and
still a contribution. Fabricated outperformance is not.

## 6. Defense one-liner

> *"Validation is walk-forward with an embargo of at least the prediction horizon, so
> no fold trains on data at or after its test window. The backtest applies a one-bar
> execution lag and per-turnover costs, and every result is stated against buy-and-hold,
> persistence, and a random baseline. Tests enforce the fold ordering and the cost/lag
> logic."*
