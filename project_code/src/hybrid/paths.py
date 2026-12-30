"""Central filesystem layout for the project.

Everything reads/writes through these paths so the pipeline stages stay decoupled:
raw (immutable snapshots) -> interim (cleaned, calendar-aligned) -> processed
(feature matrices + labels). ``external`` holds third-party datasets (FNSPID,
the Fear & Greed archive) that we do not generate ourselves.
"""
from __future__ import annotations

from pathlib import Path

# repo root = two levels up from this file: src/hybrid/paths.py -> repo/
ROOT = Path(__file__).resolve().parents[2]

CONFIGS = ROOT / "configs"
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
EXTERNAL = DATA / "external"
OUTPUTS = ROOT / "outputs"
REPORTS = ROOT / "reports"

_ALL = [RAW, INTERIM, PROCESSED, EXTERNAL, OUTPUTS, REPORTS]


def ensure_dirs() -> None:
    """Create the standard data/output directories if they do not yet exist."""
    for d in _ALL:
        d.mkdir(parents=True, exist_ok=True)
