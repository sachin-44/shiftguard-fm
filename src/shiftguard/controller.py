"""The ShiftGuard controller: a fixed decision table plus a promotion gate.

Signals (computed every batch, see simulate.py):
  input_drift        Evidently-style K-S drift on embedding PCA components (no labels needed)
  uncertainty_high   share of images in the abstention band >= 2x its validation level
  perf_degraded      balanced accuracy of the champion on recent VERIFIED labels dropped by
                     more than `perf_drop` below its validation baseline (None if too few labels)
  prevalence_shift   verified defect rate moved by >= 2x from the training defect rate
  watch_regression   during the watch window after a promotion, the new champion scores worse
                     than the previous champion on the same verified images
  label_noise_high   when accuracy looks degraded, the cross-validated label-noise estimate of
                     the RECENT verified labels exceeds `max_label_noise` (bad QA feed, not a bad model)

Verified labels are VisA ground truth replayed with a delay (they stand in for a downstream
QA station); they are never visible to the controller before `label_delay` batches.

The rules are checked top to bottom; the first match wins.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import balanced_accuracy_score

CONTINUE = "continue"
INVESTIGATE = "investigate"  # keep champion, raise the verified-label rate
ALERT_PREVALENCE = "alert_prevalence"  # tell production; do not retrain the model
ALERT_LABELS = "alert_labels"  # verified labels look unreliable: alert QA, keep the champion, do not retrain
RETRAIN = "retrain_candidate"  # train a candidate and send it through the gate
ROLLBACK = "rollback"  # restore the previous approved champion

DECISION_TABLE = [
    ("R1", "watch_regression", "New champion worse than previous one on verified images", ROLLBACK),
    (
        "R2",
        "perf_degraded and label_noise_high",
        "Accuracy looks lower, but the recent verified labels themselves look unreliable",
        ALERT_LABELS,
    ),
    ("R3", "perf_degraded", "Verified balanced accuracy dropped (enough labels, no cooldown)", RETRAIN),
    ("R4", "prevalence_shift", "Defect rate changed but verified accuracy is stable", ALERT_PREVALENCE),
    ("R5", "input_drift or uncertainty_high", "Inputs changed, no verified degradation (yet)", INVESTIGATE),
    ("R6", "otherwise", "Nothing changed", CONTINUE),
]


@dataclass
class Signals:
    input_drift: bool = False
    drift_share: float = 0.0
    uncertainty_high: bool = False
    perf_degraded: bool | None = None
    verified_ba: float | None = None
    prevalence_shift: bool = False
    verified_defect_rate: float | None = None
    watch_regression: bool = False
    label_noise: float | None = None
    label_noise_high: bool = False

    def as_dict(self) -> dict:
        return asdict(self)


def decide(s: Signals, in_cooldown: bool = False) -> tuple[str, str]:
    """Return (rule id, action) for one batch."""
    if s.watch_regression:
        return "R1", ROLLBACK
    if s.perf_degraded and not in_cooldown:
        return ("R2", ALERT_LABELS) if s.label_noise_high else ("R3", RETRAIN)
    if s.prevalence_shift and not s.perf_degraded:
        return "R4", ALERT_PREVALENCE
    if s.input_drift or s.uncertainty_high or s.perf_degraded:
        return "R5", INVESTIGATE
    return "R6", CONTINUE


def wilson_bounds(k: int, n: int, conf: float) -> tuple[float, float]:
    """One-sided Wilson score bounds for a proportion k/n at confidence `conf`."""
    from scipy.stats import norm

    if n == 0:
        return 0.0, 1.0
    z = norm.ppf(conf)
    ph = k / n
    centre = (ph + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def verified_degradation(
    y: np.ndarray, pred: np.ndarray, baseline: float, drop: float, conf: float
) -> tuple[float, bool]:
    """Balanced accuracy on verified labels and whether it is credibly below the baseline.

    Degraded only if the point estimate is `drop` below the baseline AND even the optimistic
    (upper Wilson) bound of balanced accuracy is below the baseline, so a handful of unlucky
    labels cannot trigger a retrain.
    """
    y, pred = np.asarray(y), np.asarray(pred).astype(int)
    pos, neg = y == 1, y == 0
    tpr = pred[pos].mean() if pos.any() else np.nan
    tnr = 1 - pred[neg].mean() if neg.any() else np.nan
    ba = float((tpr + tnr) / 2)
    tpr_hi = wilson_bounds(int(pred[pos].sum()), int(pos.sum()), conf)[1]
    tnr_hi = wilson_bounds(int((1 - pred[neg]).sum()), int(neg.sum()), conf)[1]
    upper = (tpr_hi + tnr_hi) / 2
    return ba, bool(ba < baseline - drop and upper < baseline)


def feedback_noise(X_base, y_base, X_fb, y_fb, fit, folds: int = 3, seed: int = 0, groups=None) -> float:
    """Cross-validated label-noise estimate for the verified feedback (confident-learning style).

    Each feedback fold is predicted by a head trained on the trusted training images plus the
    OTHER feedback folds. Genuine labels from a shifted domain are learnable, so disagreement
    stays low; randomly flipped labels are not, so disagreement jumps. Unlike comparing with
    the current champion, this does not confuse "the champion is wrong under the new
    conditions" with "the labels are wrong".

    Returns NaN when there are fewer than `folds` distinct images of either class (not enough to
    estimate the noise); callers treat NaN as "too noisy" (fail closed).

    groups: image ids. The stream can show the same image twice, so folds are split by image
    (StratifiedGroupKFold); otherwise a copy of the predicted image would sit in the fitting fold.

    Threshold: the heads use class_weight="balanced", which multiplies the odds by n_normal /
    n_defect. Predicting the most likely label (what a disagreement rate needs) therefore means
    p >= 1 - prevalence of the fitting labels, not p >= 0.5.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    y_fb = np.asarray(y_fb)
    groups = np.arange(len(y_fb)) if groups is None else np.asarray(groups)
    n_groups_per_class = [len(np.unique(groups[y_fb == c])) for c in (0, 1)]
    if min(n_groups_per_class) < folds:
        # Amendment 1: fail CLOSED. Too few distinct images to estimate the noise means the
        # labels cannot be vouched for, so the gate blocks and rule R2 holds the retrain.
        return float("nan")
    pred = np.zeros(len(y_fb), dtype=int)
    for a, b in StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(X_fb, y_fb, groups):
        y_fit = np.concatenate([y_base, y_fb[a]])
        head = fit(np.concatenate([X_base, X_fb[a]]), y_fit)
        pred[b] = head.predict_proba(X_fb[b])[:, 1] >= 1.0 - y_fit.mean()
    return float((pred != y_fb).mean())


def noise_too_high(noise: float | None, limit: float) -> bool:
    """Fail closed: an estimate that could not be made counts as too high."""
    return noise is not None and (not np.isfinite(noise) or noise > limit)


def gate(champion, candidate, golden: tuple, holdout: tuple, noise: float, cfg: dict) -> dict:
    """Promotion gate. All three checks must pass.

    golden    clean, trusted golden-gate images (Amendment 1: half of validation, never used to
              fit, calibrate or threshold any model): no regression
    holdout   verified recent stream images held out from candidate training: must improve
    noise     cross-validated label-noise estimate of the feedback (feedback_noise): must be low
    """
    Xg, yg = golden
    Xh, yh = holdout

    def ba(m, X, y):
        return float(balanced_accuracy_score(y, m.proba(X) >= m.threshold)) if len(np.unique(y)) > 1 else np.nan

    v = {
        "golden_champion": ba(champion, Xg, yg),
        "golden_candidate": ba(candidate, Xg, yg),
        "holdout_champion": ba(champion, Xh, yh),
        "holdout_candidate": ba(candidate, Xh, yh),
        "feedback_noise": float(noise),
    }
    v["holdout_defects"] = int(np.sum(yh))
    enough = v["holdout_defects"] >= cfg.get("min_holdout_defects", 1) and v["holdout_defects"] < len(yh)
    if cfg.get("mode") == "update_check":
        # 27 Dec 2026: the shipped update check (update_check.py, our exact rule) in place of the tuned
        # holdout gain: on the holdout's verified images the two models' disagreements are labelled already,
        # so the rule runs to its verdict; deploy only when the lower bound on the saving over the batches
        # left covers one harmful update. The golden and label-noise checks stay.
        from .update_check import Prices, check

        served = cfg.get("checked_on") == "served"
        v["checked_on"] = "served" if served else "past"
        if served:  # only the disagreements the check asks for are labelled: no holdout scores, no defect floor
            v["holdout_champion"] = v["holdout_candidate"] = float("nan")
            v["holdout_defects"] = None
            enough = True
        says_old = champion.proba(Xh) >= champion.threshold
        says_new = candidate.proba(Xh) >= candidate.threshold
        uc = check(
            says_old,
            says_new,
            {i: bool(t) for i, t in enumerate(yh)},
            prices=Prices(**cfg["prices"]),
            items_per_period=int(cfg["items_per_period"]),
            periods_left=max(int(cfg["periods_left"]), 1),
            decisions=int(cfg.get("decisions", 1)),
            method="exact",
            seed=int(cfg.get("seed", 0)),
        )
        v["update_check"] = {k: uc.to_dict()[k] for k in ("action", "reason", "saving_lo", "saving_hi", "labelled")}
        checks = {
            "golden_ok": v["golden_candidate"] >= v["golden_champion"] - cfg["golden_tolerance"],
            "gain_ok": bool(enough and uc.action == "deploy"),
            "feedback_ok": bool(np.isfinite(v["feedback_noise"]) and v["feedback_noise"] <= cfg["max_feedback_noise"]),
        }
        return {"passed": all(checks.values()), "checks": checks, "values": v}
    if cfg.get("mode") == "certified":
        # Amendment 24: the certified rule of Amendment 23 inside the streaming controller. Promote only if
        # the golden check passes and the alpha-quantile of the paired, class-stratified bootstrap
        # holdout BA gain is above zero; no tuned gain threshold and no label-noise check.
        from .certify import lower_bound_bootstrap

        right_old = (champion.proba(Xh) >= champion.threshold) == yh
        right_new = (candidate.proba(Xh) >= candidate.threshold) == yh
        lb = lower_bound_bootstrap(right_old, right_new, yh, cfg.get("alpha", 0.05), cfg.get("seed", 0))
        v["gain_lower_bound"] = round(lb, 4)
        checks = {
            "golden_ok": v["golden_candidate"] >= v["golden_champion"] - cfg["golden_tolerance"],
            "gain_ok": bool(enough and lb > 0),
        }
        return {"passed": all(checks.values()), "checks": checks, "values": v}
    checks = {
        "golden_ok": v["golden_candidate"] >= v["golden_champion"] - cfg["golden_tolerance"],
        "gain_ok": bool(enough and v["holdout_candidate"] - v["holdout_champion"] >= cfg["min_gain"]),
        # NaN (too few distinct images to estimate the noise) fails closed
        "feedback_ok": bool(np.isfinite(v["feedback_noise"]) and v["feedback_noise"] <= cfg["max_feedback_noise"]),
    }
    return {"passed": all(checks.values()), "checks": checks, "values": v}


def artifact_parity(candidate, artifact, X_golden, min_agreement: float) -> dict:
    """Amendment 1: before promotion, score the PACKAGED artifact (what serving will run) on the
    golden-gate images and require its accept/reject decisions to match the candidate the gate
    tested. Catches packaging faults (wrong feature order, wrong threshold) that the gate, which
    tests the in-memory candidate, cannot see."""
    a = candidate.proba(X_golden) >= candidate.threshold
    b = artifact.proba(X_golden) >= artifact.threshold
    agreement = float(np.mean(a == b))
    return {"passed": agreement >= min_agreement, "agreement": agreement}


def cost_per_item(model, X_inputs, X_lab, y_lab, costs: dict) -> float:
    """Amendment 9: estimated operational cost per image of `model` under the declared costs.

    Review share: from the model's own decisions on recent unlabelled inputs (no labels needed).
    Wrong automatic decisions: on randomly chosen verified images (an unbiased sample of the
    stream), counted when the model decides the image automatically and gets it wrong.
    The model must carry the cost-aware review rule (review_cost_ratio) it would serve with."""
    review = float((model.decide(model.proba(X_inputs)) == "review").mean()) if len(X_inputs) else 0.0
    if len(y_lab) == 0:
        return float("nan")
    d = model.decide(model.proba(X_lab))
    wrong = (d != "review") & ((d == "defect") != np.asarray(y_lab).astype(bool))
    return costs["reviewed_item"] * review + costs["decision_error"] * float(wrong.mean())


def cost_gate(
    champion,
    candidate,
    golden: tuple,
    holdout: tuple,
    X_recent,
    noise: float,
    cfg: dict,
    costs: dict,
    min_cost_gain: float,
) -> dict:
    """Amendment 9: the promotion gate with the balanced-accuracy gain check replaced by a COST
    check. The golden check and the label-noise check are unchanged (gate above). The candidate
    must lower the estimated cost per image (cost_per_item: its reviews on the recent inputs plus
    its wrong automatic decisions on held-out random verified images) by at least min_cost_gain."""
    base = gate(champion, candidate, golden, holdout, noise, cfg)
    Xh, yh = holdout
    v = base["values"]
    v["cost_champion"] = cost_per_item(champion, X_recent, Xh, yh, costs)
    v["cost_candidate"] = cost_per_item(candidate, X_recent, Xh, yh, costs)
    enough = v["holdout_defects"] >= cfg.get("min_holdout_defects", 1) and v["holdout_defects"] < len(yh)
    checks = {
        "golden_ok": base["checks"]["golden_ok"],
        "cost_ok": bool(enough and v["cost_champion"] - v["cost_candidate"] >= min_cost_gain),
        "feedback_ok": base["checks"]["feedback_ok"],
    }
    return {"passed": all(checks.values()), "checks": checks, "values": v}


def expected_cost(model, X_inputs, costs: dict) -> float:
    """Amendment 10: the model's OWN label-free estimate of its cost per image under the declared
    costs: a reviewed image costs the review price; an automatic decision costs the error price
    times the calibrated probability that it is wrong. Needs no labels; it is only as good as the
    calibration, which a shift can break (the reviewed hold-out in the gate is the check on that)."""
    if len(X_inputs) == 0:
        return float("nan")
    pr = model.proba(X_inputs)
    d = model.decide(pr)
    p_wrong = np.where(d == "defect", 1.0 - pr, pr)
    c = np.where(d == "review", costs["reviewed_item"], costs["decision_error"] * p_wrong)
    return float(c.mean())
