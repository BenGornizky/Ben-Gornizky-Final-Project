# Thesis outline — mapped to Afeka's required structure

> **How to use this.** This is a *scaffold* — the structure, what each section must
> contain, which code/results/figures support it, and length guidance. **Write the prose
> yourself, in your own words.** You will defend this live; an examiner will ask you to
> explain any sentence, so every claim must be one you understand. Use this to organize,
> not to copy.

The order below follows the official guidelines (Appendix 3 — final report / "book").
English body; Hebrew abstract required; bilingual cover pages from `נהלים/`.

---

## Front matter
1. **External cover page (English)** — title, your name, supervisor (Dr. Ami Hauptman), date. Template: `נהלים/דף שער באנגלית לספר עבודת גמר.pdf`.
2. **Supervisor approval (אישור המנחה)** — signed.
3. **Acknowledgments.**
4. **Abstract (English, 1–2 pp)** — problem, approach (hybrid ML+GP + psychological factors), data, headline result, and the honest conclusion. Write this LAST.
5. **Table of contents, list of figures, list of tables, list of abbreviations** (LSTM, GP, RSI, VIX, MACD, ATR, Sharpe, Sortino, FNSPID, F&G…).

---

## 1. Introduction  (~3–5 pp)
- The problem: predicting short/medium-term stock trends; why it's hard (low signal-to-noise, non-stationarity, efficient-market pushback).
- Motivation for **two** ideas: (a) fusing ML accuracy with **GP interpretability**; (b) adding **investor-psychology / sentiment** signals.
- Research questions (verbatim from your proposal): does the hybrid beat ML-only *and* buy-and-hold net of costs, while staying interpretable? Do psychological factors add value? Can patterns (cup-and-handle) be validated?
- Foundational assumptions and scope (which markets, horizons, period).
- *Support:* `README.md`, `docs/learning/01`–`02`.

## 2. Critical literature review  (~6–10 pp)
- ML for market prediction (tree ensembles, LSTM/Transformer); GP for evolving trading rules (cite the strongly-typed-GP-for-trading line of work); sentiment/psychology in markets (FinBERT, VADER, Fear & Greed, VIX).
- **Critical**, not a list: what prior work gets wrong (lookahead, no costs, no OOS discipline, black-box-only), and where your work sits.
- *Support:* your proposal's related-work section is the seed; expand and be critical. ~20–30 references, numbered `[1]`.

## 3. Contribution  (~1–2 pp)
- State the novelty crisply: a **white-box hybrid** (GP-gated ML) with **market-implied psychological factors**, evaluated under **examiner-proof methodology** (no lookahead, walk-forward+embargo, costs), with an **honest data-availability treatment** and an **ablation** that isolates the sentiment contribution.

## 4. Data description  (~4–6 pp)
- Universe (tickers, sectors, benchmarks), period, source (Yahoo/yfinance), adjustments.
- **The tiered psychological-signal strategy** — this is a strength; explain Tier A/B/C honestly (see `docs/learning/02`). State plainly why 10-yr social/news sentiment isn't freely available and how you scoped it.
- Class balance of the directional labels per ticker (examiners ask).
- *Support:* `docs/learning/02`, `scripts/00_snapshot_data.py`, the signal-coverage table it prints.

## 5. Methodology  (~10–15 pp — the heart)
- **Features** (stationary indicators + sentiment aggregation + lags/rolling) — `docs/learning/03`.
- **Labels** (vol-scaled neutral band, forward returns) — `docs/learning/03`.
- **Models**: LightGBM (primary), RF; LSTM/Transformer (secondary). Hyperparameters listed explicitly.
- **Genetic Programming**: the strongly-typed grammar, fitness (risk-adjusted return − parsimony), bloat control — `docs/learning/05`. Show an example evolved rule and read it in plain language.
- **Hybrid combiner**: filter/ensemble/feature — `docs/learning/06`.
- **Validation & backtesting**: walk-forward + embargo, costs/slippage/execution-lag, metrics (Sharpe/Sortino/maxDD, directional P/R/F1) — `docs/learning/04`. **Devote real space to the no-lookahead guarantee** — it's your strongest defense point.

## 6. Experiments  (~3–5 pp)
- The experiment matrix (E1–E8): ML-vs-GP-vs-hybrid, ablation with/without sentiment, per-sector, per-regime, complexity-vs-performance, cup-and-handle, robustness. Describe setup and what each isolates.
- *Support:* `configs/experiments/*.yaml`, `scripts/03_run_experiment.py`, `scripts/02_run_gp.py`.

## 7. Results  (~8–12 pp)
- Present per experiment with tables + figures (equity curves, Sharpe bars, confusion matrices, per-regime heatmap, GP Pareto, cup-and-handle event study).
- Report **all baselines** (buy-and-hold, ML-only, GP-only, random) net of costs.
- **Be honest.** If the hybrid doesn't beat buy-and-hold on mega-caps, say so and dig into *why* (bull-market beta, cost drag, low signal). A rigorous negative/nuanced result is defensible and expected here.
- *Support:* `outputs/` metrics + `reports/` quantstats tear sheets.

## 8. Discussion & conclusions  (~4–6 pp)
- What the results mean; where sentiment helped/didn't (and in which regimes).
- **Limitations** (data availability, single-name long/flat, US large-cap bias, GP overfitting risk, period 2013–2023).
- Future work (broader universe, short side, richer NLP sentiment, transaction-cost sensitivity, live paper-trading).

## Back matter
- **References.**
- **Appendices**: (a) original proposal + progress report; (b) presentation slides incl. final defense; (c) **code reference + reproduce instructions** (point to the repo, `uv sync`, `pytest`, the `scripts/` pipeline); optional poster/video.
- **Hebrew abstract (1–2 pp)** + **Hebrew cover page** (`נהלים/דף שער בעברית…`).

---

### Length & tone
Target ~60–100 pp (the strong examples ran 60–140). Formal academic English, past tense for methods/results, numbered equations, captioned figures. Every hyperparameter and metric defined at first use.

### The three sentences that most impress examiners (make sure the thesis earns them)
1. "I can prove there is no lookahead — here is the test." (`docs/learning/03`, `tests/test_no_lookahead.py`)
2. "I report every result net of costs against buy-and-hold, and where my method loses, I say so and explain why."
3. "The psychological data I *can't* get, I don't pretend to — I scoped it into tiers and treated the limitation as a finding." (`docs/learning/02`)
