# 02 · Data & the honest sentiment strategy

> **Read this before the defense.** The single most likely hostile question is:
> *"Your proposal promised 10 years of Twitter, Reddit, and news sentiment — where is it?"*
> This document is your answer. The short version: **you don't fake data you can't get;
> you scope it honestly and turn the limitation into a contribution.**

## 1. The uncomfortable truth about sentiment data

The proposal (like most in this space) lists sentiment sources that were freely
scrapeable years ago but are not anymore:

| Source | 2018 reality | 2026 reality |
|--------|--------------|--------------|
| Twitter/X API | free academic access | **paid**, no free 10-yr history |
| Reddit (Pushshift) | full historical dumps | **deprecated** for developers |
| News APIs | some free history | mostly **recent-only or paid** |
| Google Trends (pytrends) | worked | library **archived (2025)**, rate-limited |

Pretending otherwise — e.g. reporting a "10-year Twitter sentiment feature" — is the
kind of claim that unravels in five minutes of questioning. So we **tier** the
psychological signals by what is *actually obtainable*, and say so in the thesis.

## 2. The three tiers

### Tier A — long-horizon, reliable, free → the ablation arm
These span the whole ~10-year study window and cost nothing. **This is the sentiment
arm that the ablation study switches on and off**, so the headline "does psychology
help?" result rests on solid ground.

| Signal | Source | What it captures | Module |
|--------|--------|------------------|--------|
| **VIX** level / change / z-score | yfinance `^VIX` (1990+) | market-wide fear | `data/prices.py`, `sentiment/market_implied.py` |
| **CNN Fear & Greed** | CNN JSON endpoint (reliable 2021-02+) | composite sentiment | `data/fear_greed.py` |
| **Put/Call ratio** | CBOE CSV *(optional, if you supply it)* | defensive positioning | `sentiment/market_implied.py` |
| **Behavioral price stats** | computed from OHLCV | crash asymmetry (skew/kurtosis), pain (drawdown), pressure (up/down volume) | `sentiment/market_implied.py` |

Behavioral stats deserve emphasis: **you can compute investor-psychology proxies
directly from price and volume** — return skewness (fear of crashes), kurtosis (fat
tails / panic), drawdown depth (pain), up-vs-down volume (buying pressure). No API,
no cost, full history.

### Tier B — fragile / optional → snapshot only
**Google Trends** (search interest in "recession", "buy stocks", a ticker). The
library is archived and rate-limited, so we snapshot once and never let a figure
depend on it. Enable with `uv sync --extra trends`; off by default.

### Tier C — a real NLP pipeline, demonstrated honestly
The proposal's FinBERT/VADER idea is genuinely valuable, so we **do** build it — but
we run it on data that actually has dates and history:

- **FNSPID** (Financial News + Stock Price Integration Dataset, 1999–2023, ~15.7M
  dated headlines for S&P 500 tickers). Run FinBERT + VADER over it to produce a
  **daily per-ticker news-sentiment series** across many years. `data/news.py`.
- **A bounded social case study**: one static, dated dump (e.g. a Kaggle
  r/wallstreetbets export) over a *scoped* window (say 2019–2022), presented as a
  methodology demonstration — explicitly **not** a 10-year signal. `data/social.py`.

## 3. How to say it in the thesis (defensible framing)

> *Free, legally accessible historical social-media sentiment at 10-year depth does
> not exist (the X API is paid; Pushshift is deprecated). We therefore separate
> **market-implied** psychological signals (VIX, put/call, CNN Fear & Greed, and
> behavioral price statistics) — available across the full study horizon and used as
> the ablation's sentiment arm — from a **textual-NLP demonstration** (FinBERT/VADER
> on the dated FNSPID news corpus, plus a bounded social-media case study). This
> scoping is a deliberate, documented limitation, not an omission.*

Keeping the **market-implied ablation arm** distinct from the **textual-NLP
demonstration** is what makes this examiner-proof: the causal claim ("sentiment
improves prediction") is tested on data that spans the whole period, while the NLP
pipeline is validated and reported as its own contribution.

## 4. Reproducibility

Everything is snapshotted once to `data/raw/` (immutable) and cached to Parquet with a
`.meta.json` recording source and date. After `scripts/00_snapshot_data.py`, the whole
pipeline runs offline — no dependence on a flaky endpoint mid-experiment.

```bash
uv run python scripts/00_snapshot_data.py            # prices + VIX + Tier-A sentiment
uv run python scripts/00_snapshot_data.py --quick    # 2 tickers, fast smoke test
```

The heavy Tier-C FinBERT pass can be offloaded once to a free Colab/Kaggle GPU; download
the cached daily-sentiment Parquet and everything else stays laptop-local.

## 5. Where each source lives in the code

```
data/prices.py         OHLCV + VIX (yfinance) -> data/raw/prices/*.parquet
data/fear_greed.py     CNN endpoint + optional archive CSV
data/news.py           FNSPID streaming loader (Tier C)
data/social.py         static social dump loader (Tier C, bounded)
data/trends.py         pytrends snapshot (Tier B, optional)
sentiment/base.py      the SentimentSource contract: tidy [date, ticker, signal, value]
sentiment/market_implied.py   VIX / Fear&Greed / put-call / behavioral sources
sentiment/aggregate.py collect enabled sources -> one tidy frame (graceful skips)
```

Adding or removing a signal is a **config edit** in `configs/sentiment.yaml`
(`enabled: true/false`), which is exactly the switch the ablation study flips.
