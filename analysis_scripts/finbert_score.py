"""Score news headlines with FinBERT (ProsusAI/finbert) and build causal daily features.

Input: one or more CSVs with columns date (UTC timestamp), ticker, title, publisher.
Causal assignment to trading days: a headline counts for day t only if it was published
before 20:00 UTC on day t (16:00 New York in summer; in winter the close is 21:00 UTC, so
this is conservative). Headlines with no time of day (00:00:00) or published later are
assigned to the next trading day. Duplicate (ticker, title) pairs are scored once.
Daily features per stock: news_sent (mean P(pos) - P(neg) of the day's headlines, 0 if none),
news_count, news_sent_5 and news_sent_21 (rolling means over trading days of the daily score,
weighting days by headline count), news_count_21. Outside each stock's coverage window
(first to last headline in the corpus) all features are missing.
Usage: finbert_score.py <out_dir> <csv> [<csv> ...]
"""
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from hybrid import paths
from hybrid.data import cache

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(4)
d = pd.concat([pd.read_csv(f) for f in sys.argv[2:]], ignore_index=True)
d["date"] = pd.to_datetime(d["date"], utc=True, errors="coerce")
d = d.dropna(subset=["date", "title"]).drop_duplicates(subset=["ticker", "title"])
print("headlines:", len(d), flush=True)

scored = OUT / "headline_scores.parquet"
if scored.exists():
    s = pd.read_parquet(scored)
else:
    tok = AutoTokenizer.from_pretrained("ProsusAI/finbert")
    m = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert").eval()
    titles = d["title"].astype(str).tolist()
    probs, t0 = [], time.time()
    with torch.no_grad():
        for i in range(0, len(titles), 64):
            x = tok(titles[i: i + 64], return_tensors="pt", padding=True, truncation=True, max_length=64)
            probs.append(torch.softmax(m(**x).logits, -1).numpy())
            if (i // 64) % 100 == 0:
                print(f"{i:,}/{len(titles):,} t={time.time()-t0:.0f}s", flush=True)
    P = np.concatenate(probs)  # columns: positive, negative, neutral
    s = d[["date", "ticker", "title"]].copy()
    s["p_pos"], s["p_neg"], s["p_neu"] = P[:, 0], P[:, 1], P[:, 2]
    s.to_parquet(scored)

cal = cache.load_df(paths.PROCESSED / "full" / "AAPL.parquet").index
cal = pd.DatetimeIndex(cal).tz_localize(None).normalize()
s["score"] = s["p_pos"] - s["p_neg"]
day = s["date"].dt.tz_convert("UTC").dt.tz_localize(None)
before_close = (day.dt.hour < 20) & ~((day.dt.hour == 0) & (day.dt.minute == 0) & (day.dt.second == 0))
# first trading day >= calendar date (if before close) or > calendar date (otherwise)
cd = day.dt.normalize()
pos_same = np.searchsorted(cal.values, cd.values, side="left")
pos_next = np.searchsorted(cal.values, cd.values, side="right")
pos = np.where(before_close, pos_same, pos_next)
ok = pos < len(cal)
s = s[ok].copy()
s["tday"] = cal[pos[ok]]
feats = {}
for tk, g in s.groupby("ticker"):
    daily = g.groupby("tday").agg(sum_score=("score", "sum"), n=("score", "size")).reindex(cal, fill_value=0)
    f = pd.DataFrame(index=cal)
    f["news_count"] = daily["n"].astype(float)
    f["news_sent"] = (daily["sum_score"] / daily["n"].replace(0, np.nan)).fillna(0.0)
    for w in (5, 21):
        f[f"news_sent_{w}"] = (daily["sum_score"].rolling(w).sum() / daily["n"].rolling(w).sum().replace(0, np.nan)).fillna(0.0)
    f["news_count_21"] = daily["n"].rolling(21).sum()
    # Outside the corpus coverage window of this stock a zero would mean "not covered",
    # not "no news", so those days are set to missing; the per-fold coverage rule then
    # excludes the features wherever they are not really observed.
    first, last = g["tday"].min(), g["tday"].max()
    f.loc[(f.index < first) | (f.index > last)] = np.nan
    f.to_parquet(OUT / f"{tk}.parquet")
    feats[tk] = {"headlines": int(daily["n"].sum()), "days_with_news": int((daily["n"] > 0).sum()),
                 "first": str(g["tday"].min().date()), "last": str(g["tday"].max().date()),
                 "mean_score": float(g["score"].mean())}
    print(tk, feats[tk], flush=True)
pd.DataFrame(feats).T.to_csv(OUT / "coverage.csv")
