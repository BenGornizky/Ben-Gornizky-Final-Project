"""Build per-ticker modelling tables (features + labels) from cached raw data.

Writes one Parquet per ticker to ``data/processed/<variant>/<TICKER>.parquet`` where
variant is ``full`` (with sentiment) or ``nosent`` (the ablation baseline). Reads the
price/sentiment snapshots produced by 00_snapshot_data.py — run that first.

    uv run python scripts/01_build_features.py --quick                 # full, 2 tickers
    uv run python scripts/01_build_features.py --quick --no-sentiment  # ablation baseline
"""
from __future__ import annotations

import typer

from hybrid import paths
from hybrid.config import load_config, set_seeds
from hybrid.data import cache
from hybrid.data import prices as prices_mod
from hybrid.features.merge import build_feature_matrix, feature_columns
from hybrid.labeling.labels import class_distribution


def main(quick: bool = False, no_sentiment: bool = False) -> None:
    cfg = load_config()
    if quick:
        cfg.data.sectors = {"Technology": ["AAPL", "MSFT"]}
        cfg.data.benchmarks = ["SPY"]
        cfg.data.start = "2020-01-01"
    paths.ensure_dirs()
    set_seeds(cfg.repro.seed, cfg.repro.deterministic)

    prices = prices_mod.snapshot_prices(cfg.data, force=False)  # loads cache
    sent_path = paths.INTERIM / "sentiment.parquet"
    sent = cache.load_df(sent_path) if sent_path.exists() else None
    if sent is None and not no_sentiment:
        print("[features] WARNING: no sentiment snapshot found; building without sentiment")
        no_sentiment = True

    variant = "nosent" if no_sentiment else "full"
    print(f"[features] variant={variant}  tickers={cfg.data.tickers}")
    for tk in cfg.data.tickers:
        ohlcv = prices.get(tk)
        if ohlcv is None or ohlcv.empty:
            print(f"    {tk}: no price data, skipping")
            continue
        full = build_feature_matrix(
            ohlcv, sent, tk, cfg.features, cfg.labeling, include_sentiment=not no_sentiment
        )
        out = paths.PROCESSED / variant / f"{tk}.parquet"
        cache.save_df(full, out, meta={"ticker": tk, "variant": variant,
                                       "n_features": len(feature_columns(full))})
        dist = class_distribution(full["label_short"])
        print(f"    {tk}: rows={len(full):5d} feats={len(feature_columns(full)):3d} "
              f"class_short={{-1:{dist[-1.0]:.2f}, 0:{dist[0.0]:.2f}, +1:{dist[1.0]:.2f}}}")
    print(f"[features] done -> {paths.PROCESSED / variant}")


if __name__ == "__main__":
    typer.run(main)
