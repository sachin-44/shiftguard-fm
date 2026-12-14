import numpy as np
import pytest

from shiftguard.drift import DriftMonitor


def test_no_drift_on_same_distribution_and_drift_on_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, (800, 30))
    mon = DriftMonitor(10, 0.05, 0.5, 0).fit(ref)
    assert not mon.check(rng.normal(0, 1, (100, 30)))["drift"]
    assert mon.check(rng.normal(0.8, 1, (100, 30)))["drift"]


def test_agrees_with_evidently():
    pytest.importorskip("evidently")
    from shiftguard.monitoring import evidently_drift

    rng = np.random.default_rng(1)
    ref = rng.normal(0, 1, (800, 30))
    mon = DriftMonitor(10, 0.05, 0.5, 0).fit(ref)
    for shift in (0.0, 0.3, 1.0):
        cur = rng.normal(shift, 1, (100, 30))
        _, share = evidently_drift(mon, ref, cur, 0.5, 0.05)
        assert abs(share - mon.check(cur)["drift_share"]) < 1e-9
