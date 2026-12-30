"""Tweets about AAPL, MSFT and GOOG/GOOGL, 2015-2019 (Hugging Face mirror of the public
'Tweets about the Top Companies from 2015 to 2020' dataset: khaihernlow/tweets-about-the-top-companies-from-2015-to-2020).
Streams Company_Tweet.jsonl (tweet -> ticker) and Tweet.jsonl, keeps only the study
stocks, and scores each tweet with VADER (compound score in [-1, 1]); no text is stored.
Usage: fetch_tweets.py <out.parquet>"""
import io
import json
import sys
import time
import urllib.request

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

sys.stdout.reconfigure(encoding="utf-8")
BASE = "https://huggingface.co/datasets/khaihernlow/tweets-about-the-top-companies-from-2015-to-2020/resolve/main/data/"
KEEP = {"AAPL": "AAPL", "MSFT": "MSFT", "GOOG": "GOOGL", "GOOGL": "GOOGL"}
UA = {"User-Agent": "thesis-research-script (academic use)"}


def stream(name):
    r = urllib.request.urlopen(urllib.request.Request(BASE + name, headers=UA))
    return io.TextIOWrapper(r, encoding="utf-8", errors="replace")


t0 = time.time()
tk_of = {}
for line in stream("Company_Tweet.jsonl"):
    d = json.loads(line)
    if d["ticker_symbol"] in KEEP:
        tk_of.setdefault(d["tweet_id"], set()).add(KEEP[d["ticker_symbol"]])
print("tweet ids for study stocks:", len(tk_of), f"t={time.time()-t0:.0f}s", flush=True)

vs = SentimentIntensityAnalyzer()
rows, n = [], 0
for line in stream("Tweet.jsonl"):
    n += 1
    d = json.loads(line)
    tks = tk_of.get(d["tweet_id"])
    if tks:
        c = vs.polarity_scores(d["body"])["compound"]
        for tk in tks:
            rows.append((tk, d["post_date"], c, d["retweet_num"], d["like_num"]))
    if n % 500_000 == 0:
        print(f"read={n:,} kept={len(rows):,} t={time.time()-t0:.0f}s", flush=True)
df = pd.DataFrame(rows, columns=["ticker", "post_date", "vader", "retweets", "likes"])
df["ts"] = pd.to_datetime(df["post_date"], unit="s", utc=True)
df.drop(columns="post_date").to_parquet(sys.argv[1])
print("DONE", len(df), df.groupby("ticker").size().to_dict(), f"t={time.time()-t0:.0f}s", flush=True)
