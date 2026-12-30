# Progress report scaffold (דוח התקדמות — Appendix 2)

> **How to use this.** The guidelines require the progress report to (1) open with a table
> of **changes vs the original proposal**, then (2) present the **updated proposal sections
> + preliminary results + progress against the work plan**. Below is the structure with the
> real changes and preliminary numbers pre-filled from the built system. **Rewrite in your
> own words** and drop in the figures once the full experiments run.

---

## 1. Changes relative to the original proposal (required opening table)

| Area | Original proposal | Update | Why |
|------|-------------------|--------|-----|
| **Sentiment data** | Twitter/X, Reddit, news sentiment over ~10 years | **Tiered**: Tier-A *market-implied* signals (VIX, CNN Fear&Greed, put/call, behavioral price stats) as the long-horizon ablation arm; Tier-C *textual* NLP (FinBERT/VADER on FNSPID + bounded social case study) as a demonstration | Free historical social/news at 10-yr depth no longer exists (X API paid; Pushshift deprecated). Scoped honestly as a documented limitation. |
| **Methodology rigor** | Standard train/test | Added **walk-forward + embargo**, **cost/slippage/execution-lag** backtest, and an automated **no-lookahead test suite** | These are what an examiner attacks; making them airtight is a deliberate strengthening. |
| **ML models** | GBM, RF, LSTM, Transformer | **LightGBM primary** + RF; LSTM/Transformer secondary (tree ensembles are strong on tabular financial features and laptop-friendly) | Compute realism; tree models are the honest headline tier. |
| **GP** | Evolve interpretable rules | **DEAP strongly-typed GP**, fitness = risk-adjusted return − parsimony, with depth cap + double-tournament bloat control | Concrete, defensible instantiation. |
| **Evaluation** | Directional acc, Sharpe, Sortino, custom metrics | Kept all + added **ablation (with/without sentiment)**, **per-regime**, **complexity-adjusted return**, **cup-and-handle event study** | Directly answers the research questions. |
| **Work plan** | 6 phases / 14 weeks | On track: data → features → models → GP → hybrid → evaluation all implemented and tested | — |

*(Adjust rows to reflect anything else you changed. Keep it honest — examiners cross-check against the proposal.)*

## 2. Updated sections
Carry over the proposal's Introduction / Research Questions / Literature / Contribution, lightly
updated. The one section that genuinely changed is **Data** — replace the sentiment description
with the tiered strategy (see `docs/learning/02`).

## 3. Preliminary results

> Setup: 10 large-caps (Tech/Energy/Health), 2013–2023, walk-forward (expanding, embargo 21d),
> LightGBM directional model (short horizon = 5d), long/flat, **net of costs** (10 bps/side +
> slippage). Full vs no-sentiment ("nosent") ablation.

**3a. GP evolves genuinely interpretable rules** (single-split demo, `scripts/02_run_gp.py`), e.g.:
- AAPL: `(di_diff > (sent_vix_z − …))` — note it uses a **sentiment** feature; OOS Sharpe ≈ 0.66.
- MSFT: a rule over `close_to_sma_50`, `rsi_14`, `adx_14`, `sent_skew_21`; OOS Sharpe ≈ 0.64.

**3b. ML ablation — with vs without sentiment** (`scripts/03_run_experiment.py`; LightGBM,
short horizon = 5d, long/flat, **net of costs**, walk-forward over 2013–2023):

| ticker | Sharpe (full) | Sharpe (no-sent) | Δ sentiment | buy&hold Sharpe |
|--------|-------------:|-----------------:|-----------:|----------------:|
| AAPL | 0.48 | 0.46 | +0.02 | 1.13 |
| MSFT | 0.81 | 0.72 | +0.09 | 1.14 |
| NVDA | 0.11 | 0.28 | −0.17 | 1.31 |
| GOOGL | 0.36 | 0.23 | +0.13 | 0.77 |
| XOM | 0.00 | −0.08 | +0.08 | 0.37 |
| CVX | −0.29 | −0.31 | +0.02 | 0.47 |
| COP | 0.01 | −0.06 | +0.07 | 0.60 |
| JNJ | −0.08 | −0.05 | −0.03 | 0.46 |
| PFE | 0.04 | 0.26 | −0.22 | 0.22 |
| UNH | 0.78 | 0.82 | −0.04 | 0.87 |
| **mean** | **0.22** | **0.23** | **≈0.00** | **0.73** |

**Honest reading (the headline finding).** Two things stand out:
1. **The directional strategies trail buy-and-hold** on these mega-caps over a historic bull
   run — expected for a long/flat model that de-risks through part of the rally. The story is
   therefore *not* "we beat the market".
2. **On average the Tier-A psychological signals add ≈0 Sharpe**, but the per-ticker effect is
   **mixed** — sentiment helped 6 of 10 names yet materially *hurt* two (NVDA −0.17, PFE −0.22).
   That is a nuanced, defensible result: on this universe/horizon, sentiment is not a uniform
   edge. It motivates the deeper questions for the final report — *where* does it help
   (per-regime, per-sector), and does the **GP-gated hybrid** cut drawdown even when raw Sharpe
   doesn't move? Those are exactly the analyses the P7 experiment matrix runs.

*(A single-run snapshot; report multi-seed spread and per-regime breakdown in the final version.)*

## 4. Progress against the work plan
- ✅ Data acquisition & preprocessing (prices, VIX, Fear & Greed, behavioral signals; FNSPID/social loaders)
- ✅ Feature engineering + labels + leakage guards (29 automated tests green)
- ✅ Model development (LightGBM/RF; GP rule evolution; hybrid combiner)
- ✅ Evaluation framework (ablation, regimes, custom metrics, cup-and-handle)
- ⏳ Remaining: full experiment matrix across sectors/regimes, LSTM/Transformer + FinBERT NLP arm, final figures, write-up.

## 5. Next steps (to the final report)
Run the complete experiment matrix; add the deep-learning + textual-sentiment arms; generate
quantstats tear sheets; and complete the write-up and defense prep (see `docs/thesis/DEFENSE_QA.md`).
