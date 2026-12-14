"""Stage `train`: offline baselines E1-E4 on every backbone whose features exist.

  E1 handcrafted features + logistic head          (handcrafted)
  E2 ResNet-18 ImageNet features + logistic head   (resnet18)
  E3 frozen DINOv2 ViT-S/14 + logistic head        (dinov2_vits14)
  E4 E3 + Platt calibration on the validation split
Calibrated variants are reported for every backbone (suffix "+cal").

Each run: fit on the train split (clean images), pick the threshold and abstention band on
validation, score the untouched test split under every image variant. 3 seeds, mean and
95% t-interval. Every run is logged to MLflow; the best calibrated model (seed 0) is saved
as the initial champion for the registry stage.
"""

from __future__ import annotations

import time

import joblib
import mlflow
import numpy as np
import pandas as pd
from scipy import stats

from .config import load_params, path
from .model import build_deployable, calibrate, fit_head, metrics

EXPERIMENT_ID = {"handcrafted": "E1", "resnet18": "E2", "dinov2_vits14": "E3"}


def load_split(p: dict, seed: int):
    proc = path(p["data"]["processed_dir"], "x").parent
    y = pd.read_csv(proc / "manifest.csv")["label"].to_numpy()
    split = pd.read_csv(proc / "splits.csv")[f"seed_{seed}"].to_numpy()
    return y, {s: np.nonzero(split == s)[0] for s in ("train", "val", "test", "stream")}


def ci95(v: np.ndarray) -> float:
    return float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0


def main() -> None:
    p = load_params()
    mlflow.set_tracking_uri(p["mlflow"]["tracking_uri"])
    mlflow.set_experiment("offline-baselines")
    rows, best = [], None
    for backbone in p["features"]["backbones"]:
        fpath = path(p["features"]["dir"], f"{backbone}.npz")
        if not fpath.exists():
            print(f"skip {backbone}: {fpath} not found (run the Colab notebook)")
            continue
        F = dict(np.load(fpath))
        extract_ms = float(F.pop("ms_per_image")[0])
        for seed in p["seeds"]:
            y, idx = load_split(p, seed)
            tr, va, te = idx["train"], idx["val"], idx["test"]
            head = fit_head(F["clean"][tr], y[tr], p["model"]["pca_components"], p["model"]["C"], seed)
            for calibrated in (False, True):
                h = calibrate(head, F["clean"][va], y[va]) if calibrated else head
                model = build_deployable(h, F["clean"][va], y[va], backbone, p["model"]["review_rate"])
                name = EXPERIMENT_ID[backbone] + ("+cal" if calibrated else "")
                t0 = time.perf_counter()
                model.proba(F["clean"][te])
                head_ms = (time.perf_counter() - t0) / len(te) * 1000
                with mlflow.start_run(run_name=f"{name}-{backbone}-s{seed}"):
                    mlflow.log_params(
                        {"experiment": name, "backbone": backbone, "seed": seed, "calibrated": calibrated, **p["model"]}
                    )
                    for variant in p["shifts"]["variants"]:
                        m = metrics(y[te], model.proba(F[variant][te]), model.threshold)
                        rows.append(
                            {
                                "experiment": name,
                                "backbone": backbone,
                                "calibrated": calibrated,
                                "seed": seed,
                                "variant": variant,
                                **m,
                                "extract_ms": extract_ms,
                                "head_ms": head_ms,
                            }
                        )
                        mlflow.log_metrics({f"{variant}_{k}": v for k, v in m.items() if np.isfinite(v)})
                    mlflow.log_metrics({"extract_ms_per_image": extract_ms, "head_ms_per_image": head_ms})
                    if calibrated and seed == p["seeds"][0]:
                        clean_auroc = metrics(y[te], model.proba(F["clean"][te]), model.threshold)["auroc"]
                        rank = ("dinov2_vits14", "resnet18", "handcrafted").index(backbone)
                        if best is None or rank < best[0]:
                            model.version = "v1"
                            best = (rank, model, clean_auroc)
    df = pd.DataFrame(rows)
    out = path("results", "offline_runs.csv")
    df.to_csv(out, index=False)
    num = ["auroc", "ap", "balanced_acc", "f1", "recall", "false_reject_rate", "ece", "brier", "extract_ms", "head_ms"]
    summ = []
    for (exp, variant), g in df.groupby(["experiment", "variant"], sort=False):
        r = {"experiment": exp, "backbone": g.backbone.iloc[0], "variant": variant, "n_seeds": len(g)}
        for c in num:
            r[c] = g[c].mean()
            r[c + "_ci95"] = ci95(g[c].to_numpy())
        summ.append(r)
    pd.DataFrame(summ).to_csv(path("results", "offline_summary.csv"), index=False)
    if best:
        joblib.dump(best[1], path("models", "offline_best.joblib"))
        print(f"initial champion: {best[1].backbone} (+cal), clean test AUROC={best[2]:.3f}")


if __name__ == "__main__":
    main()
