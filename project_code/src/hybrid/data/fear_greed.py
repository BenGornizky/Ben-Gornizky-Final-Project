"""CNN Fear & Greed Index loader.

There is no official API. CNN exposes a JSON endpoint that backs their dashboard;
it is reliable from 2021-02 onward. For a longer (approximate) history we optionally
stitch a local archive CSV placed at ``data/external/fear_greed_archive.csv``
(columns: date,value) — pre-2021 values are community-reconstructed and flagged
approximate in the thesis.
"""
from __future__ import annotations

import io

import pandas as pd

from .. import paths
from . import cache

_ENDPOINT = "https://production.dataviz.cnn.io/index/fearandgreed/graphdata"
# CNN blocks default python-requests UA; a browser-like UA is required.
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"
    ),
    "Accept": "application/json",
}


def fetch_live(start: str = "2021-02-01", timeout: int = 20) -> pd.DataFrame:
    """Fetch the historical Fear & Greed series from CNN. Columns: [date, value].

    The endpoint only serves data back to ~Feb 2021 and returns HTTP 500 for earlier
    start dates, so we try progressively later starts (and finally the bare endpoint,
    which returns ~1 recent year) until one succeeds.
    """
    import requests

    candidates: list[str] = []
    for c in [start, "2021-02-01", "2022-01-01", ""]:
        if c not in candidates:
            candidates.append(c)

    last_err: Exception | None = None
    for c in candidates:
        url = f"{_ENDPOINT}/{c}" if c else _ENDPOINT
        try:
            resp = requests.get(url, headers=_HEADERS, timeout=timeout)
            resp.raise_for_status()
            hist = resp.json().get("fear_and_greed_historical", {}).get("data", [])
            if hist:
                df = pd.DataFrame(hist)
                df["date"] = pd.to_datetime(df["x"], unit="ms").dt.tz_localize(None).dt.normalize()
                return (
                    df.rename(columns={"y": "value"})[["date", "value"]]
                    .dropna()
                    .sort_values("date")
                    .reset_index(drop=True)
                )
        except Exception as e:  # noqa: BLE001 — try the next candidate start
            last_err = e
            continue
    raise RuntimeError(f"Fear & Greed endpoint failed for all start dates; last error: {last_err}")


def _load_archive() -> pd.DataFrame | None:
    p = paths.EXTERNAL / "fear_greed_archive.csv"
    if not p.exists():
        return None
    df = pd.read_csv(io.StringIO(p.read_text(encoding="utf-8")))
    df.columns = [c.lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
    return df[["date", "value"]].dropna().sort_values("date")


def load_or_fetch(start: str, end: str, force: bool = False) -> pd.DataFrame:
    """Cached Fear & Greed series clipped to [start, end].

    Uses ``data/raw/fear_greed.parquet`` if present; otherwise stitches the optional
    local archive with a live fetch, caches, and returns. On network failure the
    archive alone is used; if neither is available, an empty frame is returned so
    the pipeline degrades gracefully.
    """
    path = paths.RAW / "fear_greed.parquet"
    if path.exists() and not force:
        df = cache.load_df(path)
    else:
        parts = []
        arch = _load_archive()
        if arch is not None:
            parts.append(arch)
        try:
            parts.append(fetch_live(start="2021-02-01"))
        except Exception as e:  # noqa: BLE001 — graceful degradation is intentional
            print(f"[fear_greed] live fetch failed ({type(e).__name__}: {e}); using archive only")
        if not parts:
            return pd.DataFrame(columns=["date", "value"])
        df = pd.concat(parts, ignore_index=True)
        df = df.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
        cache.save_df(df, path, meta={"source": "cnn+archive"})
    mask = (df["date"] >= pd.Timestamp(start)) & (df["date"] <= pd.Timestamp(end))
    return df.loc[mask].reset_index(drop=True)
