"""Tiny Parquet cache helpers.

Every network fetch is written to ``data/raw`` once, with a sidecar ``.meta.json``
recording provenance (source, snapshot date, row count). Downstream code reads the
cached Parquet, so the whole pipeline is reproducible and offline after one snapshot.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def save_df(df: pd.DataFrame, path: str | Path, meta: dict[str, Any] | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    if meta is not None:
        meta = {**meta, "rows": int(len(df)), "columns": list(map(str, df.columns))}
        path.with_suffix(".meta.json").write_text(
            json.dumps(meta, indent=2, default=str), encoding="utf-8"
        )
    return path


def load_df(path: str | Path) -> pd.DataFrame:
    return pd.read_parquet(Path(path))


def exists(path: str | Path) -> bool:
    return Path(path).exists()


def safe_name(symbol: str) -> str:
    """Filesystem-safe token for a ticker (``^VIX`` -> ``VIX``)."""
    return symbol.replace("^", "").replace("/", "_").replace("=", "_")
