# Start here — how to learn this codebase

> This project is a **learning/reference implementation** to be understood, adapted, and
> **defended in your own words** — not copied. Read these in order; each maps to code you
> can run and to a section of the thesis.

## Read in this order

| # | Doc | What you'll understand | Defense weight |
|---|-----|------------------------|:--:|
| 02 | [Data & sentiment strategy](02_data_and_sentiment_strategy.md) | why sentiment is *tiered*, and how to defend the data limitation | ★★★ |
| 03 | [Features, labels & the no-lookahead proof](03_features_labels_and_leakage.md) | how features/labels are built and *proven* leak-free | ★★★ |
| 04 | [Validation & backtesting](04_validation_and_backtesting.md) | walk-forward + embargo, costs, honest baselines | ★★★ |
| 05 | [Genetic Programming](05_genetic_programming.md) | how readable rules evolve; overfitting defenses | ★★★ |
| 06 | [Hybrid & interpretability](06_hybrid_and_interpretability.md) | how ML + GP combine; why it's falsifiable | ★★ |

Then the thesis deliverables in [`../thesis/`](../thesis/): the **outline**, the **defense
Q&A**, and the **progress-report scaffold**.

## Run it yourself (the fastest way to learn)

```bash
uv sync                                   # environment
uv run pytest                             # the correctness guarantees (read these tests!)
uv run python scripts/00_snapshot_data.py --quick     # pull a little real data
uv run python scripts/01_build_features.py --quick    # build features + labels
uv run python scripts/02_run_gp.py --quick            # evolve & print interpretable rules
uv run python scripts/03_run_experiment.py --quick    # the ablation
```

## The mental model in one paragraph

Prices and psychological signals (VIX, Fear & Greed, behavioral stats) become **features**;
future returns become **labels**. A **LightGBM** model predicts direction; a **Genetic
Program** evolves a *readable* rule. The **hybrid** trades only when both agree. Everything
is validated **walk-forward with an embargo** and backtested **net of costs**, and the
pipeline is *proven* unable to see the future by an automated test. The honest question
isn't "did we beat the market" but "does the interpretable, psychology-aware hybrid add
measurable value out-of-sample, net of costs — and where does it not?"
