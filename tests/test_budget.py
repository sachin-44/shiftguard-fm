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
