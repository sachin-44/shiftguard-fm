"""Amendment 49's full run on one GPU (for example a Kaggle notebook with a T4 or P100), in one go.

Run from a copy of this repository on the GPU machine:
    pip install -r requirements.lock && pip install huggingface_hub==2.8.0 && pip install -e . --no-deps
    python scripts/kaggle_amendment49.py            # every world, category and seed in params.yaml
    python scripts/kaggle_amendment49.py --part 0 --parts 4   # a quarter of them, to fit a session

Writes results/amendment49/probs/*.npz (per-image scores: keep them on the machine) and
results/amendment49/decide_partN.csv (costs per period and policy: the only file to bring back).
A finished stream is skipped on a rerun, so a session cut short can be resumed.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shiftguard.config import load_params, path  # noqa: E402
from shiftguard.ftstream import decide, generate  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    p = load_params()
    cats = p["a35_m2ad_light"]["test_classes"]
    items = [(w, c, s) for w in p["amendment49"]["worlds"] for s in p["amendment49"]["seeds"] for c in cats]
    mine = items[a.part :: a.parts]
    out = path("results", "amendment49", "probs", "x").parent
    for w, c, s in mine:
        f = out / f"{w}_{c}_{s}.npz"
        if not f.exists():
            t0 = time.perf_counter()
            generate(w, c, s, a.device)
            print(f"done {w} {c} {s} in {time.perf_counter() - t0:.0f}s", flush=True)
    res = pd.concat(
        [decide(out / f"{w}_{c}_{s}.npz", k, w).assign(stream=f"{w}_{c}_{s}") for w, c, s in mine for k in ("ft", "fz")]
    )
    res.to_csv(out.parent / f"decide_part{a.part}.csv", index=False)
    print(res.groupby(["kind", "policy"]).cost.sum().div(len(mine)).round(1))


if __name__ == "__main__":
    main()
