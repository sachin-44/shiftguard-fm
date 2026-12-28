"""Amendment 49's full run on one GPU (for example a Kaggle notebook with a T4 or P100), in one go.

Run from a copy of this repository on the GPU machine:
    pip install -r requirements.lock && pip install huggingface_hub==2.8.0 && pip install -e . --no-deps
    python scripts/kaggle_amendment49.py            # every world, category and seed in params.yaml
    python scripts/kaggle_amendment49.py --part 0 --parts 4   # a quarter of them, to fit a session

Writes results/amendment49/probs/*.npz (per-image scores: keep them on the machine) and
results/amendment49/decide_partN.csv (costs per period and policy: the only file to bring back).
A finished stream is skipped on a rerun, so a session cut short can be resumed.
Streams run seed by seed (all of seed 8400 before 8401), so a run cut short leaves whole seeds.
Guards declared before any run (addendum of 29 Dec): stop after the first stream if it took over
20 minutes; stop starting new streams once --budget-hours have passed. The decide table is also printed
gzipped and base64-encoded between two marker lines, so it can be read back from the run's log.
"""

from __future__ import annotations

import argparse
import base64
import gzip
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
    ap.add_argument("--budget-hours", type=float, default=9.0)
    a = ap.parse_args()
    p = load_params()
    cats = p["a35_m2ad_light"]["test_classes"]
    items = [(w, c, s) for s in p["amendment49"]["seeds"] for w in p["amendment49"]["worlds"] for c in cats]
    mine = items[a.part :: a.parts]
    out = path("results", "amendment49", "probs", "x").parent
    start, first = time.perf_counter(), True
    for w, c, s in mine:
        f = out / f"{w}_{c}_{s}.npz"
        if f.exists():
            continue
        if time.perf_counter() - start > a.budget_hours * 3600:
            print(f"budget of {a.budget_hours} h reached: stopping before {w} {c} {s}", flush=True)
            break
        t0 = time.perf_counter()
        generate(w, c, s, a.device)
        took = time.perf_counter() - t0
        print(f"done {w} {c} {s} in {took:.0f}s", flush=True)
        if first and took > 1200:
            print("first stream took over 20 minutes: stopping, as declared", flush=True)
            break
        first = False
    done = [(w, c, s) for w, c, s in mine if (out / f"{w}_{c}_{s}.npz").exists()]
    res = pd.concat(
        [
            decide(out / f"{w}_{c}_{s}.npz", k, w).assign(stream=f"{w}_{c}_{s}")
            for w, c, s in done
            for k in ("ft", "lora", "fz")
        ]
    )
    res.to_csv(out.parent / f"decide_part{a.part}.csv", index=False)
    print(res.groupby(["kind", "policy"]).cost.sum().div(len(done)).round(1))
    blob = base64.b64encode(gzip.compress(res.to_csv(index=False, float_format="%.6g").encode())).decode()
    print("=====DECIDE-BEGIN=====")
    for i in range(0, len(blob), 100):
        print(blob[i : i + 100])
    print("=====DECIDE-END=====", flush=True)


if __name__ == "__main__":
    main()
