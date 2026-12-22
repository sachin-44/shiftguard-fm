"""Amendment 29 (docs/AMENDMENT_29.md): on CLEAR-10 (DINOv2), buy labels only when the frozen drift test
fires AND a label-free estimate of the rise in errors (average thresholded confidence) over one period is
worth the labels' declared price; the threshold is the ratio of two declared prices, not tuned.

  python -m shiftguard.clearstream29 run --classes bus --seeds 100 --sub design
  python -m shiftguard.clearstream29                     # analyse
"""

from __future__ import annotations

import argparse

from . import clearstream as cs

AMENDMENT = "amendment29"
# Declared in docs/AMENDMENT_29.md: (condition, metric, a, b, predicted sign of a - b), per-seed means
DECLARED: tuple = ()


def main(sub: str = "runs") -> None:
    cs.main(sub, AMENDMENT, DECLARED, "family_ZC")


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
