"""Paired statistics for the pre-registered comparisons (docs/PREREGISTRATION.md).

Every comparison is paired by seed: both policies replay exactly the same images and label
coins, so the per-seed difference is the unit of analysis.
"""

from __future__ import annotations

import itertools

import numpy as np


def sign_flip_p(d: np.ndarray) -> float:
    """Exact two-sided paired permutation (sign-flip) test of mean(d) = 0. With n seeds it
    enumerates all 2**n sign patterns (1,024 for 10 seeds)."""
    d = np.asarray(d, dtype=float)
    n = len(d)
    if n == 0 or np.allclose(d, 0):
        return 1.0
    obs = abs(d.mean())
    signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
    null = np.abs((signs * d).mean(axis=1))
    return float(np.mean(null >= obs - 1e-12))


def bootstrap_ci(d: np.ndarray, n_boot: int = 10_000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap interval of the mean paired difference (fixed resampling seed)."""
    d = np.asarray(d, dtype=float)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
    a = (1 - level) / 2
    return float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def holm(pvals: list[float]) -> list[float]:
    """Holm step-down adjusted p-values (family-wise error control)."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


def paired(d: np.ndarray) -> dict:
    d = np.asarray(d, dtype=float)
    lo, hi = bootstrap_ci(d)
    return {
        "mean_diff": float(d.mean()),
        "ci95_low": lo,
        "ci95_high": hi,
        "p_value": sign_flip_p(d),
        "n_seeds": int(len(d)),
        "seeds_first_lower": int((d < 0).sum()),
        "seeds_tied": int((d == 0).sum()),
    }
