"""Amendment 28 (docs/AMENDMENT_28.md): Amendment 27's test (on CLEAR-10, update only when the frozen
nearest-neighbour drift test fires) repeated with frozen CLIP ViT-B/16 features instead of DINOv2.

  python -m shiftguard.clearstream28 run --classes bus --seeds 100 --sub design
  python -m shiftguard.clearstream28                     # analyse
"""

from __future__ import annotations

import argparse

from . import clearstream as cs

AMENDMENT = "amendment28"
# Declared in docs/AMENDMENT_28.md: (condition, metric, a, b, predicted sign of a - b), per-seed means
DECLARED = (
    ("all", "cost", "drift_gate", "always_update", -1),
    ("all", "cost", "drift_gate", "tuned_gate", -1),
    ("all", "harmful", "drift_gate", "always_update", -1),
    ("noisy", "harmful", "drift_gate", "drift_only", -1),
)


def main(sub: str = "runs") -> None:
    cs.main(sub, AMENDMENT, DECLARED, "family_ZB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="analyse")
    ap.add_argument("--classes", nargs="+")
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--sub", default="runs")
    a = ap.parse_args()
    if a.cmd == "run":
        cs.run(a.classes, a.seeds, a.sub, AMENDMENT)
    elif a.cmd == "design-analyse":
        main("design")
    else:
        main()
