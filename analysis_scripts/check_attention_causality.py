"""Causality check for build_attention.py: rebuild the features from raw data truncated at a
cut-off date (only what was known at the U.S. close of that day) and verify that every
feature value up to that day equals the value built from the full data.
Usage: check_attention_causality.py <raw_attention_dir> <tweets.parquet> <full_features_dir> <tmp_dir> [YYYY-MM-DD]"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAW, TW, FULL, TMP = map(Path, sys.argv[1:5])
day = sys.argv[5] if len(sys.argv) > 5 else "2018-06-15"
(TMP / "raw").mkdir(parents=True, exist_ok=True)
w = pd.read_parquet(RAW / "wikipedia_pageviews.parquet")
w[w.date < day].to_parquet(TMP / "raw" / "wikipedia_pageviews.parquet")  # views of `day` incomplete at the close
g = pd.read_parquet(RAW / "google_trends_weekly.parquet")
g["date"] = pd.to_datetime(g["date"])
g[g.date + pd.Timedelta(days=6) < day].to_parquet(TMP / "raw" / "google_trends_weekly.parquet")
t = pd.read_parquet(TW)
t[t.ts < pd.Timestamp(day + " 20:00", tz="UTC")].to_parquet(TMP / "tw.parquet")
subprocess.run([sys.executable, "-I", str(Path(__file__).with_name("build_attention.py")), str(TMP / "raw"), str(TMP / "tw.parquet"), str(TMP / "out")], check=True, capture_output=True)
bad = 0
for f in sorted(FULL.glob("*.parquet")):
    a, b = pd.read_parquet(f).loc[:day], pd.read_parquet(TMP / "out" / f.name).loc[:day]
    for c in a.columns:
        m = ~np.isclose(a[c], b[c], equal_nan=True)
        bad += int(m.sum())
print("mismatching feature values up to", day, ":", bad)
sys.exit(1 if bad else 0)
