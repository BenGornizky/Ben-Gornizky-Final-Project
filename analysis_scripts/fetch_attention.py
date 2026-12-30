"""Investor-attention data: daily English Wikipedia page views (Wikimedia REST API, from
2015-07-01) for each company, and, if reachable, weekly Google Trends interest (pytrends).
Usage: fetch_attention.py <out_dir>"""
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
WIKI = {"AAPL": "Apple_Inc.", "MSFT": "Microsoft", "NVDA": "Nvidia", "GOOGL": "Google", "XOM": "ExxonMobil",
        "CVX": "Chevron_Corporation", "COP": "ConocoPhillips", "JNJ": "Johnson_&_Johnson", "PFE": "Pfizer",
        "UNH": "UnitedHealth_Group"}
TRENDS = {"AAPL": "AAPL stock", "MSFT": "MSFT stock", "NVDA": "NVDA stock", "GOOGL": "GOOGL stock", "XOM": "XOM stock",
          "CVX": "CVX stock", "COP": "COP stock", "JNJ": "JNJ stock", "PFE": "PFE stock", "UNH": "UNH stock"}
UA = {"User-Agent": "thesis-research-script (academic use)"}

rows = []
for tk, art in ({} if (OUT / "wikipedia_pageviews.parquet").exists() else WIKI).items():
    url = (f"https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/"
           f"{urllib.parse.quote(art, safe='')}/daily/20150701/20231231")
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA)) as r:
        items = json.load(r)["items"]
    for it in items:
        rows.append({"ticker": tk, "date": pd.to_datetime(it["timestamp"][:8]), "views": it["views"]})
    print(tk, art, len(items), flush=True)
    time.sleep(0.5)
if rows:
    pd.DataFrame(rows).to_parquet(OUT / "wikipedia_pageviews.parquet")

try:
    from pytrends.request import TrendReq
    tr = TrendReq(hl="en-US", tz=0, timeout=(10, 30))  # retries need urllib3<2 in pytrends 4.9
    out = []
    for tk, kw in TRENDS.items():
        for frame in ("2013-01-01 2017-12-31", "2017-01-01 2021-12-31", "2019-01-01 2023-12-31"):
            tr.build_payload([kw], timeframe=frame, geo="US")
            df = tr.interest_over_time()
            if not df.empty:
                out.append(df[[kw]].rename(columns={kw: "svi"}).assign(ticker=tk, frame=frame).reset_index())
            print("trends", tk, frame, len(df), flush=True)
            time.sleep(8)
    if out:
        pd.concat(out).to_parquet(OUT / "google_trends_weekly.parquet")
except Exception as e:  # rate limits / blocked endpoint: record and continue
    print("GOOGLE TRENDS FAILED:", repr(e)[:300], flush=True)
print("DONE", flush=True)
