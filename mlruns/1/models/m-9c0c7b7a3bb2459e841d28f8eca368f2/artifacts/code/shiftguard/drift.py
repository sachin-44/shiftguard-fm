"""Input-drift test used inside the control loop.

It applies Evidently's default rule for numerical columns (two-sample K-S test per column,
p < 0.05 marks the column drifted, dataset drift when >= 50% of columns drift) to the top
PCA components of the frozen embeddings. The monitoring stage runs Evidently itself on the
same components and checks that both agree (see monitoring.py and tests/test_drift.py).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import ks_2samp
from sklearn.decomposition import PCA


class DriftMonitor:
    def __init__(self, n_components: int = 10, alpha: float = 0.05, share: float = 0.5, seed: int = 0):
        self.n_components, self.alpha, self.share, self.seed = n_components, alpha, share, seed

    def fit(self, X_ref: np.ndarray) -> DriftMonitor:
        self.scale_ = (X_ref.mean(0), X_ref.std(0) + 1e-8)
        self.pca_ = PCA(n_components=self.n_components, random_state=self.seed)
        self.ref_ = self.pca_.fit_transform((X_ref - self.scale_[0]) / self.scale_[1])
        return self

    def components(self, X: np.ndarray) -> np.ndarray:
        return self.pca_.transform((X - self.scale_[0]) / self.scale_[1])

    def check(self, X_cur: np.ndarray) -> dict:
        cur = self.components(X_cur)
        pvals = np.array([ks_2samp(self.ref_[:, j], cur[:, j]).pvalue for j in range(cur.shape[1])])
        drift_share = float((pvals < self.alpha).mean())
        return {"drift_share": drift_share, "drift": bool(drift_share >= self.share), "pvalues": pvals}
