from shiftguard import budget


def test_parts_are_large_real_datasets():
    assert set(budget.PARTS) == {"m2ad_view", "m2ad_light", "realiad"}
    assert "mvtec2" not in budget.PARTS


def test_amendment21_declared():
    assert len(budget.DECLARED) == 5
    assert {d[0] for d in budget.DECLARED} == {"visa", "real"}
    assert "calibrated_gate" in budget.POLICIES
