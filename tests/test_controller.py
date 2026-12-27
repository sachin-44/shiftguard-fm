import numpy as np
import pytest

from shiftguard import controller as C
from shiftguard.model import build_deployable, fit_head


@pytest.mark.parametrize(
    "signals,cooldown,expected",
    [
        (dict(watch_regression=True, perf_degraded=True), False, ("R1", C.ROLLBACK)),
        (dict(perf_degraded=True, label_noise_high=True), False, ("R2", C.ALERT_LABELS)),
        (dict(perf_degraded=True, input_drift=True), False, ("R3", C.RETRAIN)),
        (dict(perf_degraded=True), True, ("R5", C.INVESTIGATE)),  # cooldown: wait for evidence
        (dict(prevalence_shift=True, perf_degraded=False), False, ("R4", C.ALERT_PREVALENCE)),
        (dict(input_drift=True, perf_degraded=False), False, ("R5", C.INVESTIGATE)),
        (dict(uncertainty_high=True), False, ("R5", C.INVESTIGATE)),
        (dict(), False, ("R6", C.CONTINUE)),
    ],
)
def test_decision_table(signals, cooldown, expected):
    assert C.decide(C.Signals(**signals), cooldown) == expected


def test_drift_alone_never_retrains():
    # the core hypothesis: input drift without verified degradation must not trigger retraining
    for unc in (False, True):
        _, action = C.decide(C.Signals(input_drift=True, uncertainty_high=unc, perf_degraded=False))
        assert action != C.RETRAIN


def test_wilson_bounds_contain_estimate():
    lo, hi = C.wilson_bounds(3, 10, 0.8)
    assert lo < 0.3 < hi
    assert C.wilson_bounds(0, 0, 0.8) == (0.0, 1.0)


def test_degradation_needs_more_than_noise():
    y = np.array([1] * 6 + [0] * 30)
    pred_ok = np.array([1] * 5 + [0] + [0] * 27 + [1] * 3)  # BA ~0.87
    pred_bad = np.array([1] * 1 + [0] * 5 + [0] * 15 + [1] * 15)  # BA ~0.33
    assert C.verified_degradation(y, pred_ok, 0.85, 0.08, 0.8)[1] is False
    assert C.verified_degradation(y, pred_bad, 0.85, 0.08, 0.8)[1] is True


def test_feedback_noise_detects_flipped_labels():
    from conftest import synth

    Xb, yb = synth(400, seed=5)
    Xf, yf = synth(150, seed=6, shift=0.5)
    flipped = np.where(np.random.default_rng(0).random(len(yf)) < 0.35, 1 - yf, yf)
    fit = lambda X, y: fit_head(X, y, 16, 1.0, 0)  # noqa: E731
    clean = C.feedback_noise(Xb, yb, Xf, yf, fit)
    dirty = C.feedback_noise(Xb, yb, Xf, flipped, fit)
    assert clean < 0.25 < dirty


def test_gate_blocks_regression_and_noisy_feedback(trained):
    model, _, (Xv, yv) = trained
    cfg = {"golden_tolerance": 0.03, "min_gain": 0.02, "max_feedback_noise": 0.25, "min_holdout_defects": 4}
    same = C.gate(model, model, (Xv, yv), (Xv, yv), 0.05, cfg)
    assert same["checks"]["golden_ok"] and not same["checks"]["gain_ok"]  # no gain -> no promotion
    noisy = C.gate(model, model, (Xv, yv), (Xv, yv), 0.4, cfg)
    assert not noisy["checks"]["feedback_ok"] and not noisy["passed"]


class _NearestNeighbour:
    """Memorises its training rows: a duplicate of a predicted image in the fitting folds leaks."""

    def fit(self, X, y):
        self.X, self.y = X, y
        return self

    def predict_proba(self, X):
        d = ((X[:, None, :] - self.X[None]) ** 2).sum(-1)
        p = self.y[d.argmin(1)].astype(float)
        return np.c_[1 - p, p]


def test_feedback_noise_splits_folds_by_image():
    rng = np.random.default_rng(0)
    Xb, yb = rng.normal(50, 1, (20, 5)), np.array([0, 1] * 10)  # trusted rows far away
    Xu, yu = rng.normal(0, 1, (60, 5)), (rng.random(60) < 0.3).astype(int)  # labels are pure noise
    Xf, yf, ids = np.r_[Xu, Xu], np.r_[yu, yu], np.r_[np.arange(60), np.arange(60)]  # every image twice
    fit = lambda X, y: _NearestNeighbour().fit(X, y)  # noqa: E731
    leaky = C.feedback_noise(Xb, yb, Xf, yf, fit, seed=0)
    grouped = C.feedback_noise(Xb, yb, Xf, yf, fit, seed=0, groups=ids)
    assert leaky < 0.15 < grouped  # splitting by row hides the noise; splitting by image finds it


def test_gate_update_check_mode(trained):
    """gate.mode update_check: the shipped update check decides the gain; the golden and noise checks stay."""
    model, (X, y), (Xv, yv) = trained
    rng = np.random.default_rng(3)
    bad = np.where(rng.random(len(y)) < 0.4, 1 - y, y)  # a weak model: 40% of its training labels wrong
    weak = build_deployable(fit_head(X, bad, 16, 1.0, 0), Xv, yv, "synthetic", review_rate=0.1, version="v0")
    cfg = {
        "mode": "update_check",
        "golden_tolerance": 0.03,
        "max_feedback_noise": 0.25,
        "min_holdout_defects": 4,
        "prices": {"miss": 1.0, "false_alarm": 1.0, "label": 0.1, "harmful_update": 25.0},
        "items_per_period": 500,
        "periods_left": 10,
    }
    same = C.gate(model, model, (Xv, yv), (Xv, yv), 0.05, cfg)
    assert not same["passed"] and same["values"]["update_check"]["action"] == "keep"
    better = C.gate(weak, model, (Xv, yv), (Xv, yv), 0.05, cfg)
    assert better["passed"] and better["values"]["update_check"]["saving_lo"] > 0
    worse = C.gate(model, weak, (Xv, yv), (Xv, yv), 0.05, cfg)
    assert not worse["passed"]
