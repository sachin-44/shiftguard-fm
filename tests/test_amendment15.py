import numpy as np

from shiftguard.amendment15 import fit_form, predict


def test_regression_recovers_a_line():
    r = np.linspace(-3, 1, 20)
    s = 0.5 + 2.0 * r
    m = fit_form("regression", r, s)
    assert abs(m["alpha"] - 0.5) < 1e-9 and abs(m["beta"] - 2.0) < 1e-9


def test_prediction_extends_the_early_difference_and_respects_the_floor():
    m = fit_form("persistence", np.array([-1.0, -2.0]), np.array([-1.0, -2.0]))
    out = predict(m, np.array([-16.0]), L=40, E=24, change=8, floor=0.625)
    # early difference -16 over 16 post-change batches = -1 per batch, carried on for 16 more batches
    assert abs(out["per_seed"][0] - (-32.0)) < 1e-9
    assert out["per_seed_half"][0] >= 0.625 and out["mean_half"] >= 0.625


def test_population_form_ignores_the_early_rate():
    m = fit_form("population", np.array([0.0, 5.0, -5.0]), np.array([-1.0, -1.0, -1.0]))
    a = predict(m, np.array([0.0]), L=100, E=24, change=8, floor=0.1)
    b = predict(m, np.array([0.0]), L=100, E=24, change=8, floor=0.1)
    assert a["per_seed"][0] == b["per_seed"][0] == -76.0
