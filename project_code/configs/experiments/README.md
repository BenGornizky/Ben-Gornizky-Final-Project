# Experiment matrix (E1–E8)

The experiments are driven by the `scripts/` (parametrized by the top-level `configs/`),
not separate YAML files — this README maps the proposal's experiment matrix to how you run
each one, so it lines up with the thesis **Experiments** chapter.

| # | Experiment | How to run | Primary output |
|---|------------|-----------|----------------|
| **E1** | ML-only vs GP-only vs Hybrid | `scripts/05_run_full_matrix.py` | `outputs/full_matrix.json`, `reports/fig_sharpe_by_ticker.png` |
| **E2** | **Ablation** — with vs without sentiment | `scripts/03_run_experiment.py` (builds both `full` and `nosent` feature sets) | ablation Sharpe delta |
| **E3** | Per-sector (Tech / Energy / Health) | group E1 results by `configs/data.yaml` sectors | per-sector table |
| **E4** | Per-regime (bull / bear / sideways) | `scripts/05_run_full_matrix.py` (per-regime columns) | `per_regime_hybrid` in JSON |
| **E5** | Complexity vs performance (GP) | `scripts/02_run_gp.py` with varying `--population/--generations`; inspect `avg_gp_depth` vs Sharpe | Pareto scatter |
| **E6** | Cup-and-handle event study | built into `scripts/05_run_full_matrix.py` (`evaluation/patterns.py`) | event-study p-values |
| **E7** | Custom metrics (sentiment-weighted profit, complexity-adjusted return) | `evaluation/custom_metrics.py` over E1 outputs | metric tables |
| **E8** | Robustness (multi-seed, cost sensitivity) | re-run with different `repro.seed` / `configs/backtest.yaml` costs | distribution of results |

**Reproducibility knobs** live in the top-level configs: universe/period (`data.yaml`),
walk-forward + costs (`backtest.yaml`), GP (`gp.yaml`), labels (`labeling.yaml`),
sentiment sources (`sentiment.yaml`). Change a knob, re-run the script, regenerate the
report with `scripts/04_make_report.py`.

> For the **final** (full-resolution) run, drop `--fast` on `scripts/05_run_full_matrix.py`
> and raise GP `--population/--generations`; expect a longer wall-clock (GP evolves per
> fold). The `--fast` defaults exist for quick iteration.
