"""CI release gate: block a champion that misses the release thresholds on the golden set.

The golden set is the golden-gate half of the clean validation split of the shipped model's seed
(see results/release.json),
the same set the promotion gate uses, exported by the registry stage to
tests/fixtures/golden.npz. Test data never reaches CI. Amendment 1: no model was fit, calibrated
or thresholded on these images, so the check is no longer in-sample. It is still a small set
(about 350 images), so it guards against a broken or badly regressed model; the accuracy
estimates are the test-split results in docs/RESULTS.md.

  python -m shiftguard.release_gate --model models/champion.joblib --golden tests/fixtures/golden.npz
"""

from __future__ import annotations

import argparse
import json
import sys

import joblib
import numpy as np

from .config import load_params
from .model import metrics


def check(model, X: np.ndarray, y: np.ndarray, rules: dict) -> dict:
    m = metrics(y, model.proba(X), model.threshold)
    results = {
        "auroc": (m["auroc"], m["auroc"] >= rules["min_auroc"]),
        "balanced_acc": (m["balanced_acc"], m["balanced_acc"] >= rules["min_balanced_acc"]),
        "recall": (m["recall"], m["recall"] >= rules["min_recall"]),
        "ece": (m["ece"], m["ece"] <= rules["max_ece"]),
    }
    return {
        "passed": all(ok for _, ok in results.values()),
        "checks": {k: {"value": v, "ok": ok} for k, (v, ok) in results.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--golden", required=True)
    a = ap.parse_args()
    model = joblib.load(a.model)
    g = np.load(a.golden)
    out = check(model, g["X"], g["y"], load_params()["release_gate"])
    print(json.dumps({"model": model.version, **out}, indent=2))
    sys.exit(0 if out["passed"] else 1)


if __name__ == "__main__":
    main()
