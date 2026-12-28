"""Lightweight scikit-learn heads on frozen features, plus the deployable model wrapper.

A deployed model = head pipeline + decision threshold + abstention band.
Images whose defect probability falls inside the band go to human review instead of
being auto-accepted or auto-rejected.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DECISIONS = ("normal", "defect", "review")


def make_head(n_features: int, pca_components: int, C: float, seed: int, kind: str = "logreg") -> Pipeline:
    """The frozen-feature head: scaling, PCA, then a classifier.

    kind "logreg" (every stage up to Amendment 47): logistic regression, classes balanced.
    kind "mlp" (Amendment 48, docs/AMENDMENT_48.md): one hidden layer of 64 ReLU units, scikit-learn's
    default settings otherwise, fixed before any run; classes are balanced by the weights in fit_head."""
    # params.yaml keeps the familiar inverse strength C; scikit-learn 1.10 takes alpha = 1 / C
    k = min(pca_components, n_features)
    if kind == "logreg":
        clf = LogisticRegression(alpha=1.0 / C, class_weight="balanced", max_iter=5000, random_state=seed)
    elif kind == "mlp":
        clf = MLPClassifier(hidden_layer_sizes=(64,), max_iter=200, random_state=seed)
    else:
        raise ValueError(f"unknown head kind {kind!r}")
    return Pipeline([("scale", StandardScaler()), ("pca", PCA(n_components=k, random_state=seed)), ("clf", clf)])


def fit_head(X, y, pca_components: int, C: float, seed: int, sample_weight=None, kind: str = "logreg") -> Pipeline:
    head = make_head(X.shape[1], min(pca_components, len(X) - 1), C, seed, kind)
    if kind == "mlp":  # class balance by weight, as class_weight="balanced" does for logistic regression
        y = np.asarray(y)
        cls, counts = np.unique(y, return_counts=True)
        bal = dict(zip(cls, len(y) / (len(cls) * counts), strict=True))
        w = np.array([bal[v] for v in y])
        sample_weight = w if sample_weight is None else w * np.asarray(sample_weight)
        with warnings.catch_warnings():  # 200 steps, fixed in advance; not converging is expected
            warnings.simplefilter("ignore", ConvergenceWarning)
            head.fit(X, y, clf__sample_weight=sample_weight)
        return head
    head.fit(X, y, clf__sample_weight=sample_weight)
    return head


def calibrate(head, X_val, y_val):
    """Platt scaling on the validation split (the head itself stays frozen)."""
    cal = CalibratedClassifierCV(FrozenEstimator(head), method="sigmoid")
    cal.fit(X_val, y_val)
    return cal


def youden_threshold(y, p) -> float:
    """Threshold that maximises balanced accuracy (Youden's J) on validation data."""
    cands = np.unique(np.concatenate([p, [0.5]]))
    best, best_t = -1.0, 0.5
    for t in cands:
        ba = balanced_accuracy_score(y, p >= t)
        if ba > best:
            best, best_t = ba, float(t)
    return best_t


def oof_threshold_metrics(y, p, folds: int = 5, seed: int = 0) -> dict:
    """Balanced accuracy / F1 with the threshold chosen on the OTHER folds.

    Picking the threshold and measuring on the same validation images is optimistic; the
    controller compares live accuracy against this unbiased baseline instead.
    """
    from sklearn.model_selection import StratifiedKFold

    y = np.asarray(y)
    pred = np.zeros(len(y), dtype=int)
    for fit_i, eval_i in StratifiedKFold(folds, shuffle=True, random_state=seed).split(p.reshape(-1, 1), y):
        t = youden_threshold(y[fit_i], p[fit_i])
        pred[eval_i] = p[eval_i] >= t
    return {"balanced_acc": float(balanced_accuracy_score(y, pred)), "f1": float(f1_score(y, pred, zero_division=0))}


def ece(y, p, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def metrics(y, p, threshold: float) -> dict:
    y = np.asarray(y)
    pred = (p >= threshold).astype(int)
    normals, defects = y == 0, y == 1
    out = {
        "auroc": roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan,
        "ap": average_precision_score(y, p) if y.sum() > 0 else np.nan,
        "balanced_acc": balanced_accuracy_score(y, pred),
        "f1": f1_score(y, pred, zero_division=0),
        "recall": pred[defects].mean() if defects.any() else np.nan,
        "false_reject_rate": pred[normals].mean() if normals.any() else np.nan,
        "ece": ece(y, p),
        "brier": brier_score_loss(y, p),
    }
    return {k: float(v) for k, v in out.items()}


@dataclass
class DeployedModel:
    """What gets registered in MLflow and served by the API."""

    head: object
    threshold: float
    margin: float  # abstain when |p - threshold| < margin
    backbone: str
    version: str = "unregistered"
    baseline: dict = field(default_factory=dict)  # validation metrics at training time

    def proba(self, X) -> np.ndarray:
        return self.head.predict_proba(X)[:, 1]

    @property
    def n_features(self) -> int:
        return int(self.head.n_features_in_)

    @property
    def calibrated(self) -> bool:
        return isinstance(self.head, CalibratedClassifierCV)

    def decide(self, p: np.ndarray) -> np.ndarray:
        d = np.where(p >= self.threshold, "defect", "normal").astype(object)
        band = np.abs(p - self.threshold) < self.margin
        c = getattr(self, "review_cost_ratio", None)
        if c is not None:
            # Amendment 8, cost-aware abstention (Chow's rule): review an image whenever the
            # probability that its automatic decision is wrong exceeds the price of a review
            # relative to the price of a wrong decision. Off unless the attribute is set.
            band |= np.where(p >= self.threshold, 1.0 - p, p) > c
        d[band] = "review"
        return d


def expected_error(model, p: np.ndarray) -> float:
    """Label-free estimate of the auto-decision error rate from calibrated probabilities: an
    image decided "defect" is wrong with probability 1 - p, one decided "normal" with p.
    Reviewed images are not auto-decided. Used by the budget-aware rule (Amendment 1)."""
    d = model.decide(p)
    auto = d != "review"
    if not auto.any():
        return 0.0
    wrong = np.where(d == "defect", 1.0 - p, p)
    return float(wrong[auto].mean())


def calibrated_deployable(
    X_tr,
    y_tr,
    X_val,
    y_val,
    backbone: str,
    mcfg: dict,
    seed: int,
    version: str,
    review_rate=None,
    sample_weight=None,
    X_base=None,
    y_base=None,
):
    """The one recipe used everywhere a model is deployed (initial champion, retrained
    candidates, registry, API): fit the head on the training rows, Platt-calibrate it on the
    calibration images (X_val), then pick the threshold and review band on those same images.
    The training rows never pick the threshold.

    Amendment 1: when X_base / y_base (the golden-gate images) are given, the baseline metrics
    that the controller and the gate compare against are measured there, on images that neither
    fitted, calibrated nor thresholded the model."""
    head = fit_head(
        X_tr,
        y_tr,
        mcfg["pca_components"],
        mcfg["C"],
        seed,
        sample_weight=sample_weight,
        kind=mcfg.get("head", "logreg"),
    )
    cal = calibrate(head, X_val, y_val)
    rr = mcfg["review_rate"] if review_rate is None else review_rate
    return build_deployable(cal, X_val, y_val, backbone, rr, version, X_base, y_base)


def build_deployable(
    head, X_val, y_val, backbone: str, review_rate: float, version: str = "unregistered", X_base=None, y_base=None
):
    p = head.predict_proba(X_val)[:, 1]
    thr = youden_threshold(y_val, p)
    margin = float(np.quantile(np.abs(p - thr), review_rate)) if review_rate > 0 else 0.0
    m = DeployedModel(head, thr, margin, backbone, version)
    base = metrics(y_val, p, thr)
    base["balanced_acc_insample"], base["f1_insample"] = base["balanced_acc"], base["f1"]
    if X_base is not None:
        pb = head.predict_proba(X_base)[:, 1]
        base.update({k: v for k, v in metrics(y_base, pb, thr).items()})
        base["baseline_source"] = "golden_gate"
        base["review_rate"] = float((m.decide(pb) == "review").mean())
        base["expected_error"] = expected_error(m, pb)
    else:
        if np.bincount(np.asarray(y_val), minlength=2).min() >= 5:
            base.update(oof_threshold_metrics(np.asarray(y_val), p))
        base["review_rate"] = float((m.decide(p) == "review").mean())
        base["expected_error"] = expected_error(m, p)
    m.baseline = base
    return m
