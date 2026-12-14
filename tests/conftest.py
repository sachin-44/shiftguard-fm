import numpy as np
import pytest

from shiftguard.model import build_deployable, fit_head


def synth(n=600, d=40, rate=0.12, shift=0.0, seed=0):
    """Two Gaussian classes; `shift` moves every feature (a covariate shift)."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < rate).astype(int)
    X = rng.normal(0, 1, (n, d)) + y[:, None] * 1.2 + shift
    return X.astype(np.float32), y


@pytest.fixture(scope="session")
def trained():
    X, y = synth(seed=1)
    Xv, yv = synth(300, seed=2)
    head = fit_head(X, y, pca_components=16, C=1.0, seed=0)
    return build_deployable(head, Xv, yv, "synthetic", review_rate=0.1, version="v1"), (X, y), (Xv, yv)
