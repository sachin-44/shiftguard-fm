"""Amendment 23 (docs/AMENDMENT_23.md): a promotion rule with a stated error guarantee.

ShiftGuard's gate promotes a candidate when its balanced accuracy (BA) on 120 verified holdout images is
at least `min_gain` above the deployed model's and two heuristic checks pass (golden set, label noise).
Its thresholds were tuned, and how often it promotes a candidate that is in fact worse was measured, not
bounded. A certified gate instead promotes only when a one-sided lower confidence bound on the BA gain
is above zero at level alpha (and the golden-set check passes), so that a candidate whose true gain on
the shifted stream is not positive is promoted with probability at most alpha, whatever produced it
(clean, mislabelled or label-free training data). No label-noise estimate is needed.

Two bounds are computed on the paired holdout predictions:

- `exact`: BA gain = mean over the two classes of (p_up - p_down), where p_up (p_down) is the share of
  that class's holdout images the candidate gets right and the deployed model wrong (and vice versa).
  Lower bound = mean of (Clopper-Pearson lower bound of p_up - Clopper-Pearson upper bound of p_down),
  each at alpha/4 (union bound over two classes and two proportions). Valid in finite samples.
- `bootstrap`: the alpha quantile of the BA gain over 2,000 paired bootstrap resamples, stratified by
  class. Approximate.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import beta


def _cp_lower(k: int, n: int, a: float) -> float:
    return 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))


def _cp_upper(k: int, n: int, a: float) -> float:
    return 1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k))


def lower_bound_exact(right_old: np.ndarray, right_new: np.ndarray, y: np.ndarray, alpha: float) -> float:
    terms = []
    for c in (0, 1):
        m = y == c
        n = int(m.sum())
        if n == 0:
            return -1.0
        up = int(np.sum(right_new[m] & ~right_old[m]))
        down = int(np.sum(right_old[m] & ~right_new[m]))
        terms.append(_cp_lower(up, n, alpha / 4) - _cp_upper(down, n, alpha / 4))
    return float(np.mean(terms))


def lower_bound_bootstrap(
    right_old: np.ndarray, right_new: np.ndarray, y: np.ndarray, alpha: float, seed: int, b: int = 2000
) -> float:
    rng = np.random.default_rng(seed)
    idx = [np.nonzero(y == c)[0] for c in (0, 1)]
    if min(len(i) for i in idx) == 0:
        return -1.0
    d = right_new.astype(float) - right_old.astype(float)
    gains = np.empty(b)
    for t in range(b):
        gains[t] = np.mean([d[rng.choice(i, len(i))].mean() for i in idx])
    return float(np.quantile(gains, alpha))


def p_value_signflip(right_old: np.ndarray, right_new: np.ndarray, y: np.ndarray, seed: int, b: int = 4000) -> float:
    """Amendment 25: one-sided paired randomisation test of the BA gain. Under the null that the two models
    are exchangeable on every holdout image, each image's paired difference is equally likely to have
    either sign; the BA gain (mean over classes of the mean paired difference) is recomputed under
    random sign flips. Exact up to Monte Carlo error."""
    rng = np.random.default_rng(seed)
    d = right_new.astype(float) - right_old.astype(float)
    w = np.zeros(len(y))
    for c in (0, 1):
        m = y == c
        if m.sum() == 0:
            return 1.0
        w[m] = 0.5 / m.sum()
    obs = float(np.sum(w * d))
    nz = d != 0
    if not nz.any():
        return 1.0
    flips = rng.choice((-1.0, 1.0), size=(b, int(nz.sum())))
    null = flips @ (w[nz] * np.abs(d[nz]))
    return float((1 + np.sum(null >= obs - 1e-12)) / (b + 1))


def certify(champ, cand, holdout: tuple, golden_ok: bool, alpha: float, seed: int, signflip: bool = False) -> dict:
    X, y = holdout
    right_old = (champ.proba(X) >= champ.threshold) == y
    right_new = (cand.proba(X) >= cand.threshold) == y
    lbe = lower_bound_exact(right_old, right_new, y, alpha)
    lbb = lower_bound_bootstrap(right_old, right_new, y, alpha, seed)
    out = {
        "lb_exact": round(lbe, 4),
        "lb_bootstrap": round(lbb, 4),
        "exact": bool(golden_ok and lbe > 0),
        "bootstrap": bool(golden_ok and lbb > 0),
    }
    if signflip:
        pv = p_value_signflip(right_old, right_new, y, seed)
        out["p_signflip"] = round(pv, 5)
        out["signflip"] = bool(golden_ok and pv < alpha)
    return out
