"""Amendment 6: the nearest-neighbour drift test (shiftguard.drift.NNDriftMonitor)."""

import numpy as np

from shiftguard.drift import NNDriftMonitor


def _clusters(rng, n, centres, scale=0.3):
    k = rng.integers(0, len(centres), n)
    return centres[k] + scale * rng.standard_normal((n, centres.shape[1]))


def _monitor(seed=0):
    rng = np.random.default_rng(seed)
    centres = 3 * rng.standard_normal((5, 32))
    ref, cal = _clusters(rng, 600, centres), _clusters(rng, 300, centres)
    mon = NNDriftMonitor(alpha=0.01, n_boot=4000, window_sizes=(25, 50, 75, 100), seed=1).fit(ref, cal)
    return mon, rng, centres


def test_no_alarm_on_reference_windows():
    mon, rng, centres = _monitor()
    alarms = [mon.check(_clusters(rng, 100, centres))["drift"] for _ in range(50)]
    assert np.mean(alarms) <= 0.06


def test_alarm_when_every_image_moves_slightly_off_its_product():
    mon, rng, centres = _monitor()
    X = _clusters(rng, 100, centres) + 0.35 * rng.standard_normal((1, 32))
    r = mon.check(X)
    assert r["drift"] and r["nn_p"] < 0.01 and r["nn_median"] > mon.cal_median_


def test_cached_items_give_the_same_answer_and_unprepared_sizes_work():
    mon, rng, centres = _monitor()
    F = {"clean": _clusters(rng, 200, centres)}
    items = np.arange(50)
    a = mon.check_items(F, [("clean", items[:25]), ("clean", items[25:])])
    assert len(mon._cache) == 50
    b = mon.check_items(F, [("clean", items)])
    assert a == b == mon.check(F["clean"][items])
    assert "drift" in mon.check(F["clean"][:30])  # 30 was not prepared: null built on demand
