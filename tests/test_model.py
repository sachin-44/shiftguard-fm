import numpy as np

from shiftguard.model import ece, metrics, youden_threshold


def test_abstention_band_matches_review_rate(trained):
    model, _, (Xv, yv) = trained
    rate = (model.decide(model.proba(Xv)) == "review").mean()
    assert 0.07 <= rate <= 0.13


def test_model_separates_classes(trained):
    model, _, _ = trained
    from conftest import synth

    Xt, yt = synth(400, seed=3)
    m = metrics(yt, model.proba(Xt), model.threshold)
    assert m["auroc"] > 0.9 and m["balanced_acc"] > 0.8


def test_baseline_is_out_of_fold(trained):
    model, _, _ = trained
    assert model.baseline["balanced_acc"] <= model.baseline["balanced_acc_insample"] + 1e-9


def test_youden_and_ece():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    assert 0.3 < youden_threshold(y, p) <= 0.8
    assert ece(y, p) < 0.3
