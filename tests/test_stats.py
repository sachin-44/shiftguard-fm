import numpy as np

from shiftguard.stats import bootstrap_ci, holm, paired, sign_flip_p


def test_sign_flip_is_exact():
    # all 10 differences negative: only the all-negative and all-positive patterns are as extreme
    assert abs(sign_flip_p(-np.ones(10)) - 2 / 1024) < 1e-12
    assert sign_flip_p(np.zeros(10)) == 1.0
    assert sign_flip_p(np.array([1.0, -1.0] * 5)) == 1.0


def test_bootstrap_interval_contains_the_mean():
    d = np.random.default_rng(0).normal(2.0, 1.0, 10)
    lo, hi = bootstrap_ci(d)
    assert lo < d.mean() < hi


def test_holm_matches_hand_computation():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_paired_summary():
    out = paired(np.array([-2.0, -1.0, 0.0, -3.0]))
    assert out["seeds_first_lower"] == 3 and out["seeds_tied"] == 1 and out["mean_diff"] == -1.5
