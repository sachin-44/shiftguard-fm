"""Smoke test of a running API: real predictions, not only health checks.

  python scripts/smoke_predict.py http://localhost:8000

1. /predict/features on 32 normal and 32 defect rows of the committed golden features:
   the answers must be valid probabilities and decisions, and balanced accuracy on the
   rows not sent to review must be well above chance.
2. /predict on a real golden image (tests/fixtures/golden_image.png): the container embeds it
   with DINOv2 and its probability must match /predict/features on the published DINOv2
   feature row for the same image, so the served backbone is the one the results used.
"""

import sys
from pathlib import Path

import numpy as np
import requests

url = sys.argv[1].rstrip("/")
g = np.load("tests/fixtures/golden.npz")
rows = np.r_[np.flatnonzero(g["y"] == 0)[:32], np.flatnonzero(g["y"] == 1)[:32]]
X, y = g["X"][rows], g["y"][rows]
r = requests.post(f"{url}/predict/features", json={"features": X.tolist()}, timeout=60)
r.raise_for_status()
out = r.json()
p = np.asarray(out["p_defect"])
assert p.shape == (64,) and ((p >= 0) & (p <= 1)).all(), "bad probabilities"
d = np.asarray(out["decision"])
assert set(d) <= {"normal", "defect", "review"}, set(d)
keep = d != "review"
pred = d[keep] == "defect"
acc = 0.5 * (float((~pred[y[keep] == 0]).mean()) + float(pred[y[keep] == 1].mean()))
print(
    f"/predict/features: 64 rows, model {out['model_version']}, {int((~keep).sum())} to review, "
    f"balanced accuracy on the rest = {acc:.2f}"
)
assert acc > 0.6, "champion predictions look broken"

if not Path("tests/fixtures/golden_image.png").exists():
    print("SKIPPED real-image check: tests/fixtures/golden_image.png not exported yet (registry stage)")
    sys.exit(0)
raw = open("tests/fixtures/golden_image.png", "rb").read()
r = requests.post(f"{url}/predict", files={"file": ("golden.png", raw, "image/png")}, timeout=300)
r.raise_for_status()
out = r.json()
assert 0 <= out["p_defect"] <= 1 and out["decision"] in {"normal", "defect", "review"}, out
row = np.load("tests/fixtures/golden_image_features.npy")[None, :]
ref = requests.post(f"{url}/predict/features", json={"features": row.tolist()}, timeout=60).json()["p_defect"][0]
print(
    f"/predict on a real image: {out['decision']} p={out['p_defect']:.4f} ({out['latency_ms']} ms); "
    f"published features give p={ref:.4f}"
)
assert abs(out["p_defect"] - ref) < 0.02, "served DINOv2 does not reproduce the published features"
