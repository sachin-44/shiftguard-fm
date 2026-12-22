from shiftguard import budget


def test_parts_are_large_real_datasets():
    assert set(budget.PARTS) == {"m2ad_view", "m2ad_light", "realiad"}
    assert "mvtec2" not in budget.PARTS


def test_amendment21_declared():
    assert len(budget.DECLARED) == 5
    assert {d[0] for d in budget.DECLARED} == {"visa", "real"}
    assert "calibrated_gate" in budget.POLICIES


def test_amendment22_unified_tiers():
    from shiftguard import unified

    pol = {k: {"ba_shifted": 0.7, "harmful": False, "labels": 200, "cost": 400.0} for k in unified.BASELINES}
    pol["no_update"] = {"ba_shifted": 0.7, "harmful": False, "labels": 0, "cost": 380.0}
    model = {"coef": {"intercept": 0.1, "uncert_shift": 0.0, "uncert_ref": 0.0, "noise_cal": 0.0}}
    r = {"noise": 0.15, "uncert_shift": 0, "uncert_ref": 0, "noise_cal": 0, "policies": pol}
    assert unified.unified(r, model, 0.1, 0.15, 0.1)["tier"] == "direct"
    r["noise"] = 0.3
    out = unified.unified(r, model, 0.1, 0.15, 0.1)
    assert out["tier"] == "refuse" and out["cost"] == 400.0
    r["noise"] = 0.22
    assert unified.unified(r, model, 0.1, 0.15, 0.1)["tier"] == "gate"
    assert len(unified.DECLARED) == 4


def test_amendment23_bounds():
    import numpy as np

    from shiftguard.certify import lower_bound_bootstrap, lower_bound_exact

    y = np.r_[np.zeros(100, int), np.ones(20, int)]
    same = np.ones(120, bool)
    assert lower_bound_exact(same, same, y, 0.05) < 0
    assert lower_bound_bootstrap(same, same, y, 0.05, 0) <= 0
    better = same.copy()
    old = same.copy()
    old[:30] = False
    old[100:110] = False
    assert lower_bound_bootstrap(old, better, y, 0.05, 0) > 0


def test_amendment24_certified_mode_in_gate():
    import numpy as np

    from shiftguard import controller as C
    from shiftguard import streamgate

    class M:
        def __init__(self, flip):
            self.flip, self.threshold = flip, 0.5

        def proba(self, X):
            return np.where(self.flip, 1 - X[:, 0], X[:, 0])

    rng = np.random.default_rng(0)
    y = (rng.random(200) < 0.3).astype(int)
    X = np.c_[y.astype(float)]
    good, bad = M(False), M(True)
    cfg = {"mode": "certified", "alpha": 0.05, "golden_tolerance": 0.03, "min_holdout_defects": 4}
    assert C.gate(bad, good, (X, y), (X, y), 0.0, cfg)["passed"]
    assert not C.gate(good, bad, (X, y), (X, y), 0.0, cfg)["passed"]
    assert len(streamgate.DECLARED) == 3
