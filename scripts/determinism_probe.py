"""Fit the same stream's first model and print a checksum of its probabilities, with the CPU and the
numerical libraries' setup, to find out whether a run depends on the machine it lands on."""

import argparse
import hashlib
import json
import os
import platform

import numpy as np
from threadpoolctl import threadpool_info

from shiftguard import clearstream as cs
from shiftguard import recover_check as rc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="amendment29")
    ap.add_argument("--target", default="bus")
    ap.add_argument("--seed", type=int, default=100)
    a = ap.parse_args()
    p, cfg = rc.cfg_for(a.base, "design")
    man, X = cs.load_data(cfg.get("backbone", "dinov2_vits14"), cfg.get("dataset", "clear10"))
    cfg = {**cfg, "oracle": False, "recover": [], "baselines": False}
    rows = cs.unit(p, man, X, a.target, a.seed, False, cfg, "full")
    cpu = ""
    if os.path.exists("/proc/cpuinfo"):
        cpu = next((ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo") if ln.startswith("model name")), "")
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()[:16]
    pools = [
        {k: t.get(k) for k in ("internal_api", "num_threads", "architecture", "filepath")} for t in threadpool_info()
    ]
    print(
        json.dumps(
            {
                "cpu": cpu,
                "machine": platform.machine(),
                "digest": digest,
                "pools": pools,
                "cost": [r["cost"] for r in rows if r["policy"] in ("no_update", "always_update")],
            },
            indent=1,
        )
    )
    print("np", np.__version__)


if __name__ == "__main__":
    main()
