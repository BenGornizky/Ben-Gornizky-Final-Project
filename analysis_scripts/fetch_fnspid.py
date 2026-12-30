"""Stream FNSPID All_external.csv (5.7 GB, Hugging Face: Zihan1004/FNSPID) and keep only the
headlines of the ten study stocks (GOOG is mapped to GOOGL). Nothing else is stored.
Usage: fetch_fnspid.py <out.csv> [file name in Stock_news/] [column offset]"""
import csv
import io
import sys
import time
import urllib.request

NAME = sys.argv[2] if len(sys.argv) > 2 else "All_external.csv"
OFF = int(sys.argv[3]) if len(sys.argv) > 3 else 0
URL = "https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/main/Stock_news/" + NAME
KEEP = {"AAPL", "MSFT", "NVDA", "GOOGL", "GOOG", "XOM", "CVX", "COP", "JNJ", "PFE", "UNH"}
csv.field_size_limit(2**31 - 1)
req = urllib.request.Request(URL, headers={"User-Agent": "research-script"})
t0, n, kept = time.time(), 0, 0
with urllib.request.urlopen(req) as r, open(sys.argv[1], "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["date", "ticker", "title", "publisher"])
    rd = csv.reader(io.TextIOWrapper(r, encoding="utf-8", errors="replace", newline=""))
    next(rd)
    for row in rd:
        n += 1
        if len(row) > 4 + OFF and row[2 + OFF] in KEEP:
            sym = row[2 + OFF]
            w.writerow([row[0 + OFF], "GOOGL" if sym == "GOOG" else sym, row[1 + OFF], row[4 + OFF]])
            kept += 1
        if n % 1_000_000 == 0:
            print(f"rows={n:,} kept={kept:,} t={time.time()-t0:.0f}s", flush=True)
print(f"DONE rows={n:,} kept={kept:,} t={time.time()-t0:.0f}s", flush=True)
