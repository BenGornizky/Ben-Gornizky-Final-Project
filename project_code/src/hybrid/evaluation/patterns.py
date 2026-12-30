"""Cup-and-handle detection + event study (proposal experiment E6).

A pragmatic, transparent detector — NOT a claim of a perfect one. It flags a classic
cup-and-handle: a rounded base (two rims at similar height with a deep trough between),
followed by a shallow handle pullback, then a breakout above the rim. We then run an
**event study**: the distribution of forward returns after breakouts vs a baseline, with
a t-test and a bootstrap CI.

Caveat to state plainly in the thesis: pattern-mining like this is **prone to
data-snooping** (many parameter choices, multiple comparisons). Treat any positive result
as exploratory and report the multiple-comparison risk. Detection uses only trailing data
at the breakout bar, so the event timing itself is causal (the handle-depth check
looks only at bars up to the breakout; an earlier version looked 25 bars past the right
rim, i.e. past the breakout, which leaked future prices into the event selection).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class CupHandleParams:
    cup_min: int = 40          # min cup length (bars)
    cup_max: int = 150         # max cup length
    rim_tol: float = 0.04      # left/right rim height similarity (tight)
    min_depth: float = 0.18    # cup trough at least this far below the rim (a real cup)
    max_depth: float = 0.55    # reject collapses that aren't cups
    handle_max_len: int = 25
    handle_max_depth: float = 0.10
    min_gap: int = 40          # min bars between detected breakouts (avoid re-detecting one base)
    round_tol: float = 0.6     # trough must sit near the MIDDLE of the base (rounded, not a V at an edge)


def detect_cup_and_handle(close: pd.Series, p: CupHandleParams | None = None) -> list[pd.Timestamp]:
    """Return breakout dates where a cup-and-handle completed (rim resistance broken)."""
    p = p or CupHandleParams()
    px = close.astype("float64").to_numpy()
    idx = close.index
    events: list[pd.Timestamp] = []
    n = len(px)
    last_event_end = -1

    for right in range(p.cup_min, n):
        if right <= last_event_end + p.min_gap:
            continue
        for cup_len in range(p.cup_min, min(p.cup_max, right) + 1):
            left = right - cup_len
            left_rim, right_rim = px[left], px[right]
            if abs(right_rim - left_rim) / left_rim > p.rim_tol:
                continue
            window = px[left : right + 1]
            trough = window.min()
            rim = (left_rim + right_rim) / 2.0
            depth = (rim - trough) / rim
            if depth < p.min_depth or depth > p.max_depth:
                continue
            # rounded base: the trough should sit near the middle, not at an edge (V-shape)
            trough_pos = int(window.argmin()) / cup_len
            if abs(trough_pos - 0.5) > p.round_tol / 2.0:
                continue
            # handle: shallow pullback after the right rim, then breakout above rim
            h_end = min(right + p.handle_max_len, n - 1)
            handle = px[right : h_end + 1]
            breakout_rel = np.where(handle > rim * 1.005)[0]
            if breakout_rel.size == 0:
                continue
            k = int(breakout_rel[0])
            if k < 1:  # need at least one handle bar between the right rim and the breakout
                continue
            # handle depth uses only bars up to the breakout (no look-ahead past it)
            handle_low = handle[: k + 1].min()
            if (right_rim - handle_low) / right_rim > p.handle_max_depth:
                continue
            b = right + k
            events.append(idx[b])
            last_event_end = b  # don't double-count overlapping windows
            break
    return events


def event_study(
    close: pd.Series, events: list[pd.Timestamp], horizon: int = 10, n_boot: int = 2000
) -> dict:
    """Forward returns after events vs the unconditional baseline; t-test + bootstrap CI."""
    fwd = close.shift(-horizon) / close - 1.0
    ev_ret = fwd.reindex(events).dropna()
    base = fwd.dropna()
    if len(ev_ret) < 3:
        return {"n_events": int(len(ev_ret)), "note": "too few events for inference"}

    t, pval = stats.ttest_1samp(ev_ret, base.mean())
    rng = np.random.default_rng(0)
    boot = np.array([rng.choice(ev_ret, size=len(ev_ret), replace=True).mean() for _ in range(n_boot)])
    return {
        "n_events": int(len(ev_ret)),
        "horizon": horizon,
        "event_mean_fwd_return": float(ev_ret.mean()),
        "baseline_mean_fwd_return": float(base.mean()),
        "t_stat": float(t),
        "p_value": float(pval),
        "boot_ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
    }
