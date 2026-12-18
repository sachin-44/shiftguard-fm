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


class NNDriftMonitor:
    """Amendment 6: nearest-neighbour input-drift test on the frozen embeddings.

    The marginal K-S rule above looks at the top PCA components of the whole reference set. When
    the reference holds many products, those components mostly separate products, and a change
    that moves every image a little away from its own product (a new camera position) barely
    shows (Amendment 5, Real-IAD). This test instead measures, for each image, the cosine
    distance to its nearest neighbour among the reference (training) images, and compares the
    MEDIAN distance of the monitored window with the null distribution of that median for
    reference images the reference set never contained (the calibration half of validation),
    obtained by resampling windows of the same size. Drift when the one-sided resampling p-value
    is below `alpha`. Nothing is tuned on the monitored data: the null comes from the reference
    conditions only, and k, the statistic and alpha were fixed on the VisA tuning seeds.
    """

    def __init__(self, alpha: float = 0.01, n_boot: int = 20000, window_sizes=(25, 50, 75, 100), seed: int = 0):
        self.alpha, self.n_boot, self.window_sizes, self.seed = alpha, n_boot, tuple(window_sizes), seed
        self._cache: dict = {}

    @staticmethod
    def _unit(X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)

    def distances(self, X: np.ndarray, chunk: int = 2048) -> np.ndarray:
        Xn = self._unit(X)
        out = np.empty(len(Xn), dtype=np.float64)
        for i in range(0, len(Xn), chunk):
            out[i : i + chunk] = 1.0 - (Xn[i : i + chunk] @ self.ref_.T).max(1)
        return out

    def fit(self, X_ref: np.ndarray, X_cal: np.ndarray) -> NNDriftMonitor:
        self.ref_ = self._unit(X_ref)
        cal = self.distances(X_cal)
        rng = np.random.default_rng(self.seed)
        self.null_ = {
            n: np.sort(np.median(cal[rng.integers(0, len(cal), (self.n_boot, n))], axis=1)) for n in self.window_sizes
        }
        self.cal_, self.cal_median_ = cal, float(np.median(cal))
        return self

    def _null(self, n: int) -> np.ndarray:
        if n not in self.null_:  # a window size not prepared in advance (e.g. a short last batch)
            rng = np.random.default_rng([self.seed, n])
            self.null_[n] = np.sort(np.median(self.cal_[rng.integers(0, len(self.cal_), (self.n_boot, n))], axis=1))
        return self.null_[n]

    def check_distances(self, d: np.ndarray) -> dict:
        stat = float(np.median(d))
        null = self._null(len(d))
        p = (len(null) - np.searchsorted(null, stat, side="left") + 1) / (len(null) + 1)
        return {"nn_median": stat, "nn_p": float(p), "drift": bool(p < self.alpha)}

    def check(self, X_cur: np.ndarray) -> dict:
        return self.check_distances(self.distances(X_cur))

    def check_items(self, F: dict, window: list[tuple[str, np.ndarray]]) -> dict:
        """Same test, with per-image distances cached by (variant, image index): every policy
        replays the same pre-drawn stream, so each image is scored once."""
        parts = []
        for variant, items in window:
            miss = [i for i in items if (variant, int(i)) not in self._cache]
            if miss:
                for i, dist in zip(miss, self.distances(F[variant][miss]), strict=True):
                    self._cache[(variant, int(i))] = dist
            parts.append([self._cache[(variant, int(i))] for i in items])
        return self.check_distances(np.concatenate(parts))
