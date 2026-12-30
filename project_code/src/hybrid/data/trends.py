"""Google Trends loader (Tier B — fragile/optional; snapshot-only).

`pytrends` is unmaintained (repo archived 2025) and Google aggressively rate-limits,
so Trends is treated as a best-effort supplementary signal: we snapshot once to
Parquet and never hit the network in a live loop. No figure should depend on it.
Install with the optional extra:  ``uv sync --extra trends``.
"""
from __future__ import annotations

import pandas as pd

from .. import paths
from . import cache


def snapshot_trends(
    keywords: list[str], start: str, end: str, geo: str = "US", force: bool = False
) -> pd.DataFrame:
    """Weekly search interest per keyword -> ``[date, keyword, value]`` (long, tidy-ish).

    Cached at ``data/raw/google_trends.parquet``. On any failure returns empty so the
    pipeline degrades gracefully.
    """
    path = paths.RAW / "google_trends.parquet"
    if path.exists() and not force:
        return cache.load_df(path)
    try:
        from pytrends.request import TrendReq

        pt = TrendReq(hl="en-US", tz=0)
        pt.build_payload(keywords, timeframe=f"{start} {end}", geo=geo)
        wide = pt.interest_over_time()
        if wide.empty:
            return pd.DataFrame(columns=["date", "keyword", "value"])
        wide = wide.drop(columns=[c for c in ["isPartial"] if c in wide.columns])
        long = (
            wide.reset_index()
            .melt(id_vars="date", var_name="keyword", value_name="value")
            .assign(date=lambda d: pd.to_datetime(d["date"]).dt.tz_localize(None).dt.normalize())
        )
        cache.save_df(long, path, meta={"source": "google_trends", "keywords": keywords})
        return long
    except Exception as e:  # noqa: BLE001
        print(f"[trends] unavailable ({type(e).__name__}: {e}); skipping (optional Tier-B signal)")
        return pd.DataFrame(columns=["date", "keyword", "value"])
