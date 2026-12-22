"""Amendment 27 (docs/AMENDMENT_27.md): on CLEAR-10's ten-year stream, buy labels only when the frozen
nearest-neighbour drift test (Amendment 6) fires on 100 unlabelled images of the new period, and compare
with scheduled retraining (every period, gated or not) and with not updating. Everything else is
Amendment 26's design (src/shiftguard/clearstream.py), with the two triggered policies added.

  python -m shiftguard.clearstream27 run --classes bus --seeds 100 --sub design
  python -m shiftguard.clearstream27                     # analyse
"""

from __future__ import annotations

import argparse

from . import clearstream as cs

AMENDMENT = "amendment27"
# Declared in docs/AMENDMENT_27.md: (condition, metric, a, b, predicted sign of a - b), per-seed means
DECLARED = (
    ("all", "cost", "drift_gate", "always_update", -1),
    ("all", "cost", "drift_gate", "tuned_gate", -1),
    ("all", "harmful", "drift_gate", "always_update", -1),
    ("noisy", "harmful", "drift_gate", "drift_only", -1),
)


def main(sub: str = "runs") -> None:
    cs.main(sub, AMENDMENT, DECLARED, "family_Z")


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
