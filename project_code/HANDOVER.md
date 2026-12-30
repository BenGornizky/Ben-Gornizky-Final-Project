# Handover — read me first

Hi Ben. This is a complete, working **reference implementation** of your MSc project:
a hybrid **Machine-Learning + Genetic-Programming** stock-trend predictor with
**investor-psychology / sentiment** factors, built to a real research standard and
verified end-to-end.

## Important — how to use this (and how not to)

This is a **learning and reference** codebase. Use it to **understand the material, run
the experiments, reproduce the results, and build your thesis on top of it**. But:

- **Write the thesis in your own words**, and make sure you can explain every part — you
  have a live oral defense, and examiners follow up on everything.
- The materials in [`docs/thesis/`](docs/thesis/) are **guidance and scaffolds**, not text
  to submit verbatim. The understanding and the defense have to be yours. The whole system
  is designed so that they *can* be — everything is documented to teach.

Start with [`docs/learning/00_START_HERE.md`](docs/learning/00_START_HERE.md).

## What's here

```
src/hybrid/     the system (data · sentiment · features · labeling · models · gp · hybrid · backtest · evaluation)
scripts/        00 snapshot data · 01 build features · 02 run GP · 03 ablation · 04 report · 05 full matrix
configs/        every knob (YAML, validated)
tests/          35 tests — the correctness guarantees (read test_no_lookahead.py!)
docs/learning/  00–06: the concepts, explained, mapped to code
docs/thesis/    THESIS_OUTLINE · DEFENSE_QA · PROGRESS_REPORT (your writing scaffolds)
reports/        RESULTS.md + figures (auto-generated)
outputs/        machine-readable results (full_matrix.json)
```

## What it does (one paragraph)

Prices + psychological signals (VIX, CNN Fear & Greed, behavioral price stats) become
**features**; future returns become **labels**. **LightGBM** predicts direction; a
**strongly-typed Genetic Program** evolves a *human-readable* trading rule; the **hybrid**
trades only when both agree. Everything is validated **walk-forward with an embargo** and
backtested **net of costs (commission + slippage + one-bar execution lag)**, and the
pipeline is *proven* unable to see the future by an automated test suite. There's also an
optional **LSTM/Transformer** arm and a **VADER/FinBERT** news-sentiment arm.

## Headline results (real data: 10 US large-caps, 2013–2023; see `reports/RESULTS.md`)

| approach | mean OOS Sharpe (net of costs) |
|---|---|
| GP-only (interpretable rules) | **0.37** |
| Hybrid (GP-gated ML) | 0.21 |
| ML-only (LightGBM) | 0.20 |
| Buy-and-hold | **0.73** |

Two honest findings to build the thesis around: (1) the **interpretable GP rules were
competitive with — even ahead of — the black-box ML**, so interpretability didn't cost
performance; (2) all active strategies **trail buy-and-hold** in a historic bull decade,
so the story is *relative* value (per-regime, per-approach, drawdown), not "beating the
market". A separate ablation found the market-implied sentiment layer adds ≈0 on average
but helps some names — a nuanced, defensible result. This honesty is a strength, not a gap.

## Run it

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # if you don't have uv
uv sync                                             # environment (Python 3.11)
uv run pytest                                        # 35 tests — the guarantees
uv run python scripts/00_snapshot_data.py            # pull real data (once)
uv run python scripts/01_build_features.py           # + --no-sentiment for the ablation baseline
uv run python scripts/02_run_gp.py --quick           # evolve & print interpretable rules
uv run python scripts/03_run_experiment.py           # sentiment ablation
uv run python scripts/05_run_full_matrix.py --fast   # ML vs GP vs hybrid, per-regime, cup&handle
uv run python scripts/04_make_report.py              # regenerate reports/ figures + tables
```

macOS note: LightGBM/XGBoost need OpenMP — `brew install libomp` once.
Deep/NLP extras: `uv sync --extra deep` (torch + transformers).

## What's genuinely left for you

1. **Write the thesis** (your words) using `docs/thesis/THESIS_OUTLINE.md`, and **prep the
   defense** with `docs/thesis/DEFENSE_QA.md` — the most important document in here.
2. **(Optional) The textual-sentiment arm at depth**: download **FNSPID** and run the
   FinBERT pass once on a free Colab/Kaggle **GPU** (`data/news.py` documents it); the code
   is ready and caches the result.
3. **(Optional) Scale the experiments**: full-resolution walk-forward, multi-seed GP spread,
   more tickers / the short side, LSTM/Transformer across the matrix.

You already have a defensible, methodologically honest, working project. Good luck. 🎓
