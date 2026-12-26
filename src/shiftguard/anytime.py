"""Anytime-valid confidence sequences for a bounded mean (Waudby-Smith and Ramdas, JRSS-B 2024).

`PrPlEB` is their predictable plug-in empirical-Bernstein confidence sequence (Theorem 2) for i.i.d.
observations in [0, 1]: with probability at least 1 - alpha, the running interval contains the mean at
every time simultaneously, however the observer chooses when to stop or look. Pure Python arithmetic on
floats, one observation at a time, so results do not depend on the numerical libraries or the processor.
"""

from __future__ import annotations

import math


class PrPlEB:
    """Two-sided level-alpha confidence sequence for the mean of observations in [0, 1].

    Each tail is built at alpha/2 and the running intersection is kept, so `lo` never falls and `hi`
    never rises. `c` caps the betting fraction (the paper uses 1/2 or 3/4)."""

    def __init__(self, alpha: float, c: float = 0.5):
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        self.alpha, self.c = float(alpha), float(c)
        self.log_term = math.log(2.0 / self.alpha)
        self.t = 0
        self.sum_x = 0.0
        self.sum_sq = 0.0  # running sum of (x_i - mu_hat_{i-1})^2 for the variance plug-in
        self.mu_prev = 0.5  # mu_hat_0
        self.var_prev = 0.25  # sigma_hat^2_0
        self.sum_lam = 0.0
        self.sum_lam_x = 0.0
        self.sum_v_psi = 0.0
        self.lo, self.hi = 0.0, 1.0

    def update(self, x: float) -> tuple[float, float]:
        if not 0.0 <= x <= 1.0:
            raise ValueError("observations must lie in [0, 1]")
        self.t += 1
        t = self.t
        lam = min(math.sqrt(2.0 * self.log_term / (self.var_prev * t * math.log(1.0 + t))), self.c)
        v = 4.0 * (x - self.mu_prev) ** 2
        psi = (-math.log(1.0 - lam) - lam) / 4.0
        self.sum_lam += lam
        self.sum_lam_x += lam * x
        self.sum_v_psi += v * psi
        centre = self.sum_lam_x / self.sum_lam
        width = (self.log_term + self.sum_v_psi) / self.sum_lam
        self.lo = max(self.lo, centre - width)
        self.hi = min(self.hi, centre + width)
        # plug-ins for the next step (predictable: they use observations up to t only)
        self.sum_x += x
        mu_t = (0.5 + self.sum_x) / (t + 1)
        self.sum_sq += (x - mu_t) ** 2
        self.var_prev = (0.25 + self.sum_sq) / (t + 1)
        self.mu_prev = mu_t
        return self.lo, self.hi


def hypergeom_bounds(N: int, n: int, k: int, delta: float) -> tuple[int, int]:
    """Exact one-sided bounds, each at level `delta`, on the number K of marked items in a population of N
    after drawing n without replacement and seeing k marked: K_lo is the smallest K with
    P(X >= k | K) > delta and K_hi the largest K with P(X <= k | K) > delta. When n == N both equal k."""
    from scipy.stats import hypergeom

    if n >= N:
        return k, k
    lo = next(K for K in range(k, N - (n - k) + 1) if hypergeom.sf(k - 1, N, K, n) > delta)
    hi = next(K for K in range(N - (n - k), k - 1, -1) if hypergeom.cdf(k, N, K, n) > delta)
    return lo, hi


def looks(n_max: int, first: int = 8) -> list[int]:
    """The declared schedule of looks: 8, 16, 32, ... up to n_max (n_max itself is always a look)."""
    out, n = [], first
    while n < n_max:
        out.append(n)
        n *= 2
    return [*out, n_max]


def gain_bounds(N: int, n: int, wins: int, losses: int, delta: float) -> tuple[float, float]:
    """Bounds on the per-disagreement gain p+ - p- of a candidate over the deployed model on a finite pool
    of N disagreements, from n of them drawn without replacement: `wins` where only the candidate is right,
    `losses` where only the deployed model is right (both wrong counts zero, so this works for any number
    of classes). Each of the two counts is bounded at delta/2, so both bounds hold together with
    probability at least 1 - delta."""
    w_lo, w_hi = hypergeom_bounds(N, n, wins, delta / 2)
    l_lo, l_hi = hypergeom_bounds(N, n, losses, delta / 2)
    return (w_lo - l_hi) / N, (w_hi - l_lo) / N
