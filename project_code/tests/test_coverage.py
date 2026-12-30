"""Features with low train-fold coverage (e.g. Fear & Greed before 2021) are excluded."""
import numpy as np
import pandas as pd

from hybrid.experiments.runner import covered


def test_late_starting_feature_is_dropped():
    n = 100
    train = pd.DataFrame({"a": np.arange(n, dtype=float), "late": [np.nan] * 80 + [1.0] * 20})
    assert covered(train, ["a", "late"]) == ["a"]


def test_mostly_observed_feature_is_kept():
    train = pd.DataFrame({"b": [np.nan] * 40 + [1.0] * 60})
    assert covered(train, ["b"]) == ["b"]
