"""P3 tests: walk-forward folds are time-ordered and respect the embargo gap.

These assertions ARE the "no future in training" guarantee at the fold level and are
the second half (with test_no_lookahead) of the defense's methodology story.
"""
from __future__ import annotations

from hybrid.config import WalkForwardConfig
from hybrid.backtest.walkforward import walk_forward_folds


def test_folds_are_time_ordered_with_embargo():
    cfg = WalkForwardConfig(scheme="expanding", train_min=200, test_size=50, step=50, embargo=21)
    folds = walk_forward_folds(n=600, cfg=cfg)
    assert len(folds) > 1
    for f in folds:
        # every test index strictly after every train index
        assert f.train_idx.max() < f.test_idx.min()
        # the embargoed gap between last train and first test is >= embargo
        gap = int(f.test_idx.min() - f.train_idx.max() - 1)
        assert gap >= cfg.embargo


def test_expanding_starts_at_zero():
    cfg = WalkForwardConfig(scheme="expanding", train_min=200, test_size=50, step=50, embargo=21)
    for f in walk_forward_folds(600, cfg):
        assert f.train_idx.min() == 0


def test_rolling_window_is_fixed_length():
    cfg = WalkForwardConfig(scheme="rolling", train_min=200, test_size=50, step=50, embargo=21)
    folds = walk_forward_folds(700, cfg)
    for f in folds:
        assert len(f.train_idx) == 200  # fixed trailing window


def test_no_folds_when_series_too_short():
    cfg = WalkForwardConfig(scheme="expanding", train_min=500, test_size=50, step=50, embargo=21)
    assert walk_forward_folds(n=300, cfg=cfg) == []


def test_expanding_reuse_of_past_test_data_is_not_leakage():
    """Design intent, to pre-empt a common misconception (and a false-positive audit flag).

    In EXPANDING walk-forward, a later fold's TRAIN window legitimately overlaps an earlier
    fold's TEST window — that earlier test period is simply in the later fold's past. This
    is NOT leakage: the real invariant is that EACH fold trains strictly BEFORE ITS OWN
    test window (asserted below). OOS test windows tile without overlap, so every date is
    predicted once by a model that only saw its past.
    """
    cfg = WalkForwardConfig(scheme="expanding", train_min=200, test_size=50, step=50, embargo=21)
    folds = walk_forward_folds(600, cfg)
    # overlap between fold 1's train and fold 0's test is expected (not a bug):
    assert folds[1].train_idx.max() >= folds[0].test_idx.min()
    # the real, sufficient invariant — each fold trains strictly before its own test:
    for f in folds:
        assert f.train_idx.max() < f.test_idx.min()
    # OOS test windows do not overlap each other:
    for a, b in zip(folds, folds[1:]):
        assert a.test_idx.max() < b.test_idx.min()
