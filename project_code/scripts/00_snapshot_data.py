"""Snapshot all raw data once, then work offline.

Fetches OHLCV + VIX (yfinance), builds the enabled sentiment signals, and caches
everything under ``data/``. Re-running is cheap (reads cache) unless ``--force``.

    uv run python scripts/00_snapshot_data.py            # full universe
    uv run python scripts/00_snapshot_data.py --quick    # 2 tickers, short window (smoke test)
"""
from __future__ import annotations

import typer

from hybrid import paths
from hybrid.config import load_config, set_seeds
from hybrid.data import cache
from hybrid.data import prices as prices_mod
from hybrid.sentiment import aggregate


def main(force: bool = False, quick: bool = False) -> None:
    cfg = load_config()
    if quick:
        cfg.data.sectors = {"Technology": ["AAPL", "MSFT"]}
        cfg.data.benchmarks = ["SPY"]
        cfg.data.start = "2020-01-01"
        print("[snapshot] QUICK mode: 2 tickers, 2020+")

    paths.ensure_dirs()
    set_seeds(cfg.repro.seed, cfg.repro.deterministic)

    print(f"[snapshot] prices for {len(cfg.data.tickers)} tickers "
          f"+ {len(cfg.data.benchmarks)} benchmarks + VIX ({cfg.data.start}..{cfg.data.end})")
    prices = prices_mod.snapshot_prices(cfg.data, force=force)
    for sym, df in prices.items():
        print(f"    {sym:8s} {df.shape[0]:5d} rows  {df.index.min().date()}..{df.index.max().date()}")

    print("[snapshot] building sentiment signals ...")
    sent = aggregate.collect_sentiment(cfg, prices)
    cache.save_df(sent, paths.INTERIM / "sentiment.parquet", meta={"stage": "raw_sentiment"})
    print(aggregate.signal_summary(sent).to_string(index=False))
    print(f"[snapshot] done. sentiment rows={len(sent)} -> {paths.INTERIM / 'sentiment.parquet'}")


if __name__ == "__main__":
    typer.run(main)
