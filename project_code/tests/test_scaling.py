"""P2 test: the preprocessor fits on the training fold only (no test-fold leakage)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from hybrid.features.scaling import make_preprocessor


def test_preprocessor_fits_on_train_only():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(
        {"a": rng.normal(0.0, 1.0, 200), "b": rng.normal(5.0, 2.0, 200)}
    )
    train, test = X.iloc[:120], X.iloc[120:]

    pre = make_preprocessor()
    pre.fit(train)
    scaler = pre.named_steps["scale"]

    # Scaler statistics come from the train fold ONLY, independent of the test fold.
    assert np.allclose(scaler.mean_, train.mean().to_numpy(), atol=1e-6)
    # Transforming the (unseen) test fold uses train stats -> its mean is NOT ~0.
    z_test = pre.transform(test)
    assert not np.allclose(z_test.mean(axis=0), 0.0, atol=1e-2)
    # Transforming train yields ~0 mean / unit std.
    z_train = pre.transform(train)
    assert np.allclose(z_train.mean(axis=0), 0.0, atol=1e-6)
    assert np.allclose(z_train.std(axis=0), 1.0, atol=1e-2)
