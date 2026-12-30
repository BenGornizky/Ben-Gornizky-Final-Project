# Hybrid ML + Genetic Programming — Stock-Trend Prediction with Psychological Factors

A **reference implementation** for an MSc final project (Afeka College, Intelligent Systems). It combines:

- **Machine Learning** (LightGBM / Random Forest, plus optional LSTM / Transformer) for predictive power, and
- **Genetic Programming** (DEAP, strongly-typed) to evolve **human-interpretable** trading rules, and
- **Psychological / sentiment factors** (VIX, CNN Fear & Greed, behavioral price statistics; FinBERT news sentiment, Google Trends, Wikipedia page views and VADER tweet sentiment via `analysis_scripts/`; a put/call loader exists but no data file was available, so it is unused),

into a **hybrid** system that is backtested with strict, examiner-proof methodology.

> **This is a learning/reference codebase.** Every module ships with a plain-language explainer in [`docs/learning/`](docs/learning/). It exists to be *understood, adapted, and defended* — not copied. The written thesis and defense are the student's own work.

## Why the methodology matters more than the model

In financial ML, results are trivially faked by leaking future information. The single most convincing thing you can show an examiner is that this codebase **cannot** cheat:

- **No lookahead:** every feature at day *t* uses only data available by the close of *t*. Enforced by `tests/test_no_lookahead.py`.
- **Walk-forward validation** with an **embargo gap** — never random k-fold on a time series. Enforced by `tests/test_walkforward.py`.
- **Costs, slippage, and an execution lag** in every backtest. With the default lag of 1 a signal decided at the close of day t is held from bar t+1, which is equivalent to filling at the close that generated the signal (optimistic); lag 2 is reported as a sensitivity check.
- **Honest baselines:** buy-and-hold, ML-only, GP-only, persistence, random. The hybrid must beat them *net of costs* to mean anything.

## The honest data strategy

10 years of free Twitter/Reddit/news sentiment does **not** exist anymore. We tier the psychological signals by what is actually obtainable, and say so explicitly (see [`docs/learning/02_data_and_sentiment_strategy.md`](docs/learning/)):

| Tier | Signals | Horizon | Role |
|------|---------|---------|------|
| **A** | VIX, CNN Fear & Greed (from 2021 only, excluded by the coverage rule), behavioral price stats | ~10 yr, reliable & free | The **ablation** arm |
| **B** | Google Trends (weekly, 2013-2023), Wikipedia page views (from 2015) | long | evaluated in the thesis (Section 7.13) |
| **C** | FinBERT on FNSPID news headlines; VADER on ~2.5M tweets (AAPL, MSFT, GOOGL, 2015-2019) | uneven coverage | evaluated in the thesis (Sections 7.11, 7.13) |

## The thesis experiments

The results reported in the thesis are produced by the scripts in `../analysis_scripts/` (see its `README.md`), which call this package. Note one difference: the thesis's main ML decision rule, **P(Up) > P(Down)**, is applied in those evaluation scripts, while this package's `hybrid.combine` and `scripts/03_run_experiment.py` keep the original **P(Up) > 0.5** rule. Both rules are reported in the thesis (Section 5.3).

## Quick start

```bash
# 1. Install uv (once):  curl -LsSf https://astral.sh/uv/install.sh | sh
# 2. Create the environment (Python 3.11) and install deps:
uv sync

# 3. Run the tests (the methodology guarantees):
uv run pytest

# 4. Snapshot data once (then everything runs offline):
uv run python scripts/00_snapshot_data.py

# 5. Build features, run an experiment:
uv run python scripts/01_build_features.py
uv run python scripts/03_run_experiment.py --config configs/experiments/ablation.yaml
```

Heavy deep-learning / NLP extras (`torch`, `transformers`) install separately: `uv sync --extra deep`. The one-time FinBERT scoring pass can be offloaded to a free Colab/Kaggle GPU and the result cached to Parquet.

## Repository layout

```
configs/      YAML configs (data, features, labeling, models, gp, hybrid, backtest, experiments)
data/         raw (immutable snapshots) → interim → processed; external = FNSPID, F&G archive
src/hybrid/   data · sentiment · features · labeling · models · gp · hybrid · backtest · evaluation · experiments
scripts/      00_snapshot_data · 01_build_features · 02_run_gp · 03_run_experiment · 04_make_report
notebooks/    one per thesis figure (reads processed/ only, never fetches or fits)
tests/        the methodology guarantees (no-lookahead, walk-forward, labeling, scaling, gp)
docs/learning/ plain-language explainer per concept
```

## Reproducibility

Fixed seeds, an immutable `data/raw/` snapshot, and a locked `uv.lock` mean every figure regenerates from `data/processed/` without re-fetching. Record the snapshot date; report library versions in the thesis appendix.
