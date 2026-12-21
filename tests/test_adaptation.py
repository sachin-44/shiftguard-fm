import numpy as np

from shiftguard.adaptation import adaptation_set, balanced_accuracy


def test_adaptation_set_is_stratified_and_repeatable():
    y = np.array([0] * 90 + [1] * 10)
    a = adaptation_set(y, np.arange(100), 20, seed=7)
    b = adaptation_set(y, np.arange(100), 20, seed=7)
    assert len(a) == 20 and len(set(a)) == 20 and (a == b).all()
    assert y[a].sum() == 2


def test_balanced_accuracy():
    y = np.array([0, 0, 0, 1])
    assert balanced_accuracy(y, np.array([0, 0, 1, 1])) == (2 / 3 + 1) / 2
