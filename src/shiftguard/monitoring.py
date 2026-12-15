"""Stage `monitor`: Evidently AI drift and performance reports.

reports/evidently/drift_<variant>.html   DataDriftPreset (clean, lighting, blur, heavy_blur) on the 20 embedding PCA components
                                         (reference = training images, current = stream images
                                         under that condition)
reports/evidently/performance_blur.html  ClassificationPreset, reference = clean test images,
                                         current = the same test images under defocus blur
results/monitoring_summary.json          drift shares; the agreement between Evidently and the
                                         controller's drift test (a CONSISTENCY check: both apply
                                         the same KS share rule to the same columns); and an
                                         INDEPENDENT drift check (Amendment 1, section 7): a
                                         domain classifier on the full 768-d embeddings
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from evidently import BinaryClassification, DataDefinition, Dataset, Report
from evidently.presets import ClassificationPreset, DataDriftPreset

from .config import load_params, path
from .simulate import available_backbone, build_world

DOMAIN_AUC_THRESHOLD = 0.65  # declared in docs/AMENDMENT_1.md, section 7


def domain_auc(X_ref: np.ndarray, X_win: np.ndarray, seed: int = 0) -> float:
    """Independent drift check: 5-fold cross-validated AUC of a logistic regression that tells a
    reference sample (same size as the window) from the window, on the full embedding. 0.5 means
    the two cannot be told apart."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(seed)
    ref = X_ref[rng.choice(len(X_ref), len(X_win), replace=False)]
    X = np.vstack([ref, X_win])
    y = np.r_[np.zeros(len(ref)), np.ones(len(X_win))]
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    return float(cross_val_score(clf, X, y, cv=cv, scoring="roc_auc").mean())


def pcs_frame(monitor, X: np.ndarray) -> pd.DataFrame:
    Z = monitor.components(X)
    return pd.DataFrame(Z, columns=[f"pc{i + 1:02d}" for i in range(Z.shape[1])])


def evidently_drift(monitor, X_ref: np.ndarray, X_cur: np.ndarray, share: float, alpha: float):
    ref, cur = pcs_frame(monitor, X_ref), pcs_frame(monitor, X_cur)
    definition = DataDefinition(numerical_columns=list(ref.columns))
    report = Report([DataDriftPreset(num_method="ks", num_threshold=alpha, drift_share=share)])
    snap = report.run(
        Dataset.from_pandas(cur, data_definition=definition), Dataset.from_pandas(ref, data_definition=definition)
    )
    drifted = None
    for m in snap.dict()["metrics"]:
        if m.get("metric_name", "").startswith("DriftedColumnsCount"):
            drifted = float(m["value"]["share"])
    return snap, drifted


def main() -> None:
    p = load_params()
    c = p["controller"]
    backbone = available_backbone(p)
    world = build_world(p, backbone, p["seeds"][0])
    out_dir = path("reports", "evidently", "x").parent
    X_ref = world.F["clean"][world.idx["train"]]
    rng = np.random.default_rng(0)
    stream = world.idx["stream"]
    window = c["drift_window"] * p["stream"]["batch_size"]
    summary = {
        "backbone": backbone,
        "reference": "train split, clean",
        "window_size": window,
        "rule": f"KS p < {c['drift_alpha']} on at least {c['drift_share']:.0%} of the 20 PCA columns",
        "variants": {},
    }
    agree, total = 0, 0
    agree_dc = 0
    for variant in ("clean", "lighting", "blur", "heavy_blur"):
        snap, share = evidently_drift(
            world.monitor, X_ref, world.F[variant][stream], c["drift_share"], c["drift_alpha"]
        )
        snap.save_html(str(out_dir / f"drift_{variant}.html"))
        flags, shares, ours_flags, aucs = [], [], [], []
        for w_i in range(20):
            win = world.F[variant][rng.choice(stream, window, replace=False)]
            _, ev_share = evidently_drift(world.monitor, X_ref, win, c["drift_share"], c["drift_alpha"])
            ours = world.monitor.check(win)
            ev_flag = ev_share >= c["drift_share"]
            agree += int(ev_flag == ours["drift"])
            auc = domain_auc(X_ref, win, seed=w_i)
            aucs.append(auc)
            agree_dc += int((auc >= DOMAIN_AUC_THRESHOLD) == bool(ours["drift"]))
            total += 1
            flags.append(ev_flag)
            shares.append(ev_share)
            ours_flags.append(bool(ours["drift"]))
        # sensitivity: the same rule on windows four times larger (KS power grows with sample size)
        big = min(4 * window, len(stream))
        big_flags = []
        for _ in range(10):
            win = world.F[variant][rng.choice(stream, big, replace=False)]
            _, ev_share = evidently_drift(world.monitor, X_ref, win, c["drift_share"], c["drift_alpha"])
            big_flags.append(ev_share >= c["drift_share"])
        summary["variants"][variant] = {
            "n_stream_images": int(len(stream)),
            "evidently_drift_share_full_stream": share,
            "mean_window_drift_share": float(np.mean(shares)),
            "windows_flagged_by_evidently": float(np.mean(flags)),
            "windows_flagged_by_controller": float(np.mean(ours_flags)),
            f"windows_flagged_by_evidently_{big}_images": float(np.mean(big_flags)),
            "mean_domain_auc": float(np.mean(aucs)),
            "windows_flagged_by_domain_classifier": float(np.mean(np.array(aucs) >= DOMAIN_AUC_THRESHOLD)),
        }
    summary["evidently_vs_controller_agreement"] = agree / total
    summary["evidently_vs_controller_note"] = "consistency check: same KS test, same share rule, same columns"
    summary["domain_classifier_vs_controller_agreement"] = agree_dc / total
    summary["domain_classifier_rule"] = f"5-fold CV AUC >= {DOMAIN_AUC_THRESHOLD} on the full 768-d embedding"

    # performance report: same test images, clean vs defocus
    te = world.idx["test"]
    m = world.champion

    def frame(X):
        prob = m.proba(X)
        return pd.DataFrame({"target": world.y[te], "prediction": (prob >= m.threshold).astype(int), "prob": prob})

    definition = DataDefinition(
        numerical_columns=["prob"],
        classification=[BinaryClassification(target="target", prediction_labels="prediction", pos_label=1)],
    )
    snap = Report([ClassificationPreset()]).run(
        Dataset.from_pandas(frame(world.F["blur"][te]), data_definition=definition),
        Dataset.from_pandas(frame(world.F["clean"][te]), data_definition=definition),
    )
    snap.save_html(str(out_dir / "performance_blur.html"))
    path("results", "monitoring_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
