# Results (auto-generated from `outputs/full_matrix.json`)

![Sharpe by ticker](fig_sharpe_by_ticker.png)
![Mean Sharpe](fig_mean_sharpe.png)

## Out-of-sample Sharpe (net of costs), 10 large-caps, 2013–2023

| ticker | ML only | GP only | Hybrid | Buy&Hold | GP tree depth | cup&handle events |
|--------|--------:|--------:|-------:|---------:|--------------:|------------------:|
| AAPL | 0.30 | 0.69 | 0.37 | 1.13 | 2.6 | 10 |
| MSFT | 0.86 | 1.06 | 0.88 | 1.14 | 2.9 | 4 |
| NVDA | 0.31 | 0.85 | 0.22 | 1.31 | 1.6 | 13 |
| GOOGL | 0.69 | 0.19 | 0.71 | 0.77 | 2.5 | 7 |
| XOM | -0.18 | 0.59 | 0.08 | 0.37 | 1.8 | 7 |
| CVX | -0.35 | 0.17 | 0.17 | 0.47 | 1.8 | 10 |
| COP | -0.16 | -0.19 | -0.23 | 0.60 | 2.0 | 14 |
| JNJ | 0.00 | -0.01 | -0.28 | 0.47 | 2.0 | 3 |
| PFE | -0.03 | -0.23 | -0.20 | 0.22 | 2.0 | 8 |
| UNH | 0.51 | 0.62 | 0.39 | 0.87 | 2.1 | 6 |
| **mean** | **0.20** | **0.37** | **0.21** | **0.73** | | |

## Honest reading

- On average, **GP-only (0.37) ≥ Hybrid (0.21) ≈ ML-only (0.20)**, and all trail **buy-and-hold (0.73)** over a historic mega-cap bull run.
- The interpretable GP rules being competitive with — even ahead of — the black-box ML is a genuine, reportable result: interpretability did not cost performance here.
- The long/flat strategies under-perform passive holding because they de-risk through part of the rally. The scientific value is *relative* (per-regime, per-approach, drawdown), not an absolute market-beating claim.
- Cup-and-handle showed no significant forward-return edge (see event-study p-values); reported as an honest, data-snooping-aware negative result.
