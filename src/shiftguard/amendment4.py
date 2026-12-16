"""Amendment 4 analysis (docs/AMENDMENT_4.md): the replay suite on KolektorSDD2 with DINOv2 and
the frozen VisA thresholds, fresh seeds 800-809. Declared before the runs: a Holm family of four.

Reads results/amendment4/ksdd2/runs.csv (scripts/merge_amendment4.py), writes
results/amendment4/analysis.json.

  python -m shiftguard.amendment4
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .amendment2 import SUITE, ablations, compare, family, totals
from .config import load_params, path

FAMILY = [
    ("harmful_updates", "shiftguard", "drift_only"),
    ("operational_cost", "sg_review", "static"),
    ("operational_cost", "sg_review", "unc_review"),
    ("harmful_updates", "sg_review", "drift_only"),
]
EXPLORATORY = [
    ("operational_cost", "shiftguard", "static"),
    ("operational_cost", "sg_patience", "static"),
    ("operational_cost", "sg_review", "ddm"),
    ("operational_cost", "drift_gate", "static"),
    ("decision_errors", "sg_review", "static"),
    ("harmful_updates", "ddm", "ddm_gate"),
]


def main() -> None:
    p = load_params()
    f = path("results", "amendment4", "ksdd2", "runs.csv")
    runs = pd.read_csv(f)
    runs = runs[runs.seed.isin(p["ksdd2"]["seeds"])]
    tot = totals(runs, SUITE)
    res = {
        "declared_in": "docs/AMENDMENT_4.md",
        "seeds": sorted(runs.seed.unique().tolist()),
        "n_seeds": int(runs.seed.nunique()),
        "totals_mean": tot.groupby("policy").mean(numeric_only=True).drop(columns="seed").round(3).to_dict(),
        "family": family(tot, FAMILY),
        "exploratory": [compare(tot, *c) for c in EXPLORATORY],
        "ablations_exploratory": ablations(tot),
    }
    out = path("results", "amendment4", "analysis.json")
    out.write_text(json.dumps(res, indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)))
    print(json.dumps(res["family"], indent=1, default=str))


if __name__ == "__main__":
    main()
