"""Check that DINOv2 at the pinned revision reproduces the published features.

Re-embeds the clean version of the first N images of data/processed/images.npy and compares
them with the rows already in data/features/dinov2_vits14.npz. Writes a small JSON report.

  python scripts/check_dinov2_consistency.py 64 consistency.json
"""

import json
import sys

import numpy as np

from shiftguard.features import embed, load_backbone

n, out = int(sys.argv[1]), sys.argv[2]
images = np.load("data/processed/images.npy", mmap_mode="r")[:n]
old = np.load("data/features/dinov2_vits14.npz")["clean"][:n]
new = embed(load_backbone("dinov2_vits14"), "dinov2_vits14", np.asarray(images))
diff = float(np.abs(new - old).max())
cos = float(np.min(np.sum(new * old, 1) / (np.linalg.norm(new, axis=1) * np.linalg.norm(old, axis=1))))
rep = {"images": n, "max_abs_diff": diff, "min_cosine": cos, "consistent": bool(cos > 0.999)}
print(json.dumps(rep))
json.dump(rep, open(out, "w"))
sys.exit(0 if rep["consistent"] else 1)
