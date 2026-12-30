"""Causal daily attention / social features per stock -> <out_dir>/<TICKER>.parquet.

Wikipedia page views (daily, UTC days): the views of calendar day d are complete only after
midnight UTC, i.e. after the U.S. close of day d, so trading day t uses the views up to day
t-1. Features: wiki_abn = log(views) minus its trailing 63-day mean (abnormal attention),
wiki_chg5 = 5-day change of log views.
Google Trends (weekly, 'TICKER stock', US): each 5-year request is normalized separately, so
we use the within-request abnormal interest trends_abn = log(1 + svi) minus its trailing
8-week mean; a week labelled with its start date S is complete after S+6 and is used from
the first trading day after S+6 on. Where requests overlap, the later request with at least
8 weeks of history is used.
Tweets (AAPL, MSFT, GOOGL, 2015-2019): a tweet counts for trading day t if posted before
20:00 UTC on day t, otherwise for the next trading day. tw_sent = mean VADER compound of the
day (0 if none), tw_sent5 = 5-day count-weighted mean, tw_count = log(1 + tweets).
Outside each source's coverage window the features are missing (NaN), so the per-fold
coverage rule excludes them where they are not really observed.
Usage: build_attention.py <raw_attention_dir> <tweets.parquet> <out_dir>"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from hybrid import paths
from hybrid.data import cache

RAW, TW, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
cal = pd.DatetimeIndex(cache.load_df(paths.PROCESSED / "full" / "AAPL.parquet").index).tz_localize(None).normalize()
wiki = pd.read_parquet(RAW / "wikipedia_pageviews.parquet")
gt = pd.read_parquet(RAW / "google_trends_weekly.parquet") if (RAW / "google_trends_weekly.parquet").exists() else None
tw = pd.read_parquet(TW) if TW.exists() else None
cov = {}
for tk in sorted(wiki["ticker"].unique()):
    f = pd.DataFrame(index=cal)
    # Wikipedia
    w = wiki[wiki.ticker == tk].set_index("date")["views"].astype(float).sort_index()
    lw = np.log1p(w)
    abn = (lw - lw.rolling(63).mean().shift(1))
    chg = lw - lw.shift(5)
    # views of day d usable from the first trading day after d
    pos = np.searchsorted(cal.values, (w.index + pd.Timedelta(days=1)).values, side="left")
    tmp = pd.DataFrame({"wiki_abn": abn.values, "wiki_chg5": chg.values, "p": pos})
    tmp = tmp[tmp.p < len(cal)].groupby("p").last()
    f.loc[cal[tmp.index], ["wiki_abn", "wiki_chg5"]] = tmp[["wiki_abn", "wiki_chg5"]].values
    f[["wiki_abn", "wiki_chg5"]] = f[["wiki_abn", "wiki_chg5"]].ffill(limit=3)
    f.loc[f.index < w.index.min() + pd.Timedelta(days=64), ["wiki_abn", "wiki_chg5"]] = np.nan
    cov[f"{tk}_wiki"] = (str(w.index.min().date()), str(w.index.max().date()))
    # Google Trends
    if gt is not None and (gt.ticker == tk).any():
        g = gt[gt.ticker == tk].copy()
        g["date"] = pd.to_datetime(g["date"])
        parts = []
        for frame, h in g.groupby("frame"):
            h = h.sort_values("date").set_index("date")["svi"].astype(float)
            l = np.log1p(h)
            a = (l - l.rolling(8).mean().shift(1)).dropna()
            parts.append(pd.DataFrame({"abn": a, "start": h.index.min()}))
        allp = pd.concat(parts).reset_index().sort_values(["date", "start"])
        best = allp.groupby("date").last()["abn"]  # latest-starting request with history
        avail = best.index + pd.Timedelta(days=7)  # week complete after start + 6 days
        pos = np.searchsorted(cal.values, avail.values, side="left")
        s = pd.Series(best.values, index=pos)
        s = s[s.index < len(cal)].groupby(level=0).last()
        f["trends_abn"] = np.nan
        f.loc[cal[s.index], "trends_abn"] = s.values
        f["trends_abn"] = f["trends_abn"].ffill(limit=7)
        cov[f"{tk}_trends"] = (str(best.index.min().date()), str(best.index.max().date()))
    # Tweets
    if tw is not None and (tw.ticker == tk).any():
        t = tw[tw.ticker == tk]
        ts = t["ts"].dt.tz_convert("UTC").dt.tz_localize(None)
        d = ts.dt.normalize()
        p = np.where(ts.dt.hour < 20, np.searchsorted(cal.values, d.values, side="left"),
                     np.searchsorted(cal.values, d.values, side="right"))
        ok = p < len(cal)
        daily = pd.DataFrame({"p": p[ok], "v": t["vader"].values[ok]}).groupby("p").agg(s=("v", "sum"), n=("v", "size"))
        dd = pd.DataFrame(0.0, index=cal, columns=["s", "n"])
        dd.loc[cal[daily.index], ["s", "n"]] = daily[["s", "n"]].values
        f["tw_sent"] = (dd.s / dd.n.replace(0, np.nan)).fillna(0.0)
        f["tw_sent5"] = (dd.s.rolling(5).sum() / dd.n.rolling(5).sum().replace(0, np.nan)).fillna(0.0)
        f["tw_count"] = np.log1p(dd.n)
        first, last = cal[daily.index.min()], cal[daily.index.max()]
        f.loc[(f.index < first) | (f.index > last), ["tw_sent", "tw_sent5", "tw_count"]] = np.nan
        cov[f"{tk}_tweets"] = (str(first.date()), str(last.date()), int(dd.n.sum()))
    f.astype(float).to_parquet(OUT / f"{tk}.parquet")
pd.Series(cov).to_json(OUT / "coverage.json", indent=1)
print(pd.Series(cov).to_string())
