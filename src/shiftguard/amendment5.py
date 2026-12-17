"""Amendment 5 analysis (docs/AMENDMENT_5.md): the external suite on Real-IAD (camera positions C1-C3
before the change, C4-C5 after) with DINOv2 and
the frozen VisA thresholds, fresh seeds 900-909. Declared before the runs: a Holm family of four.

Reads results/amendment5/realiad/runs.csv (scripts/merge_amendment5.py), writes
results/amendment5/analysis.json.

  python -m shiftguard.amendment5
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .amendment2 import ablations, compare, family, totals
from .config import load_params, path
from .simulate import EXTERNAL_SCENARIOS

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


def diagnostics(runs: pd.DataFrame) -> dict:
    """Not declared: how large the camera change was for the never-updated model, how often the
    drift monitor flagged it, and how often each policy retrained (results/amendment5/realiad)."""
    st = runs[runs.policy == "static"]
    ba = st.groupby("scenario").post_change_oracle_ba.mean()
    per_seed = runs.groupby(["policy", "seed"])[["retrains", "promotions"]].sum().groupby("policy").mean()
    drift = json.loads(path("results", "amendment5", "realiad", "drift_share.json").read_text())
    return {
        "static_balanced_accuracy_reference_views": round(float(ba["ext_stable"]), 4),
        "static_balanced_accuracy_after_camera_change": round(float(ba["real_lighting"]), 4),
        "drift_monitor": drift,
        "retrains_per_seed": per_seed["retrains"].round(2).to_dict(),
        "promotions_per_seed": per_seed["promotions"].round(2).to_dict(),
    }


def main() -> None:
    p = load_params()
    f = path("results", "amendment5", "realiad", "runs.csv")
    runs = pd.read_csv(f)
    runs = runs[runs.seed.isin(p["external"]["realiad"]["seeds"])]
    # totalled over the four external scenarios (declared in docs/AMENDMENT_5.md, section 3)
    tot = totals(runs, EXTERNAL_SCENARIOS)
    res = {
        "declared_in": "docs/AMENDMENT_5.md",
        "scenarios": EXTERNAL_SCENARIOS,
        "seeds": sorted(runs.seed.unique().tolist()),
        "n_seeds": int(runs.seed.nunique()),
        "totals_mean": tot.groupby("policy").mean(numeric_only=True).drop(columns="seed").round(3).to_dict(),
        "family": family(tot, FAMILY),
        "exploratory": [compare(tot, *c) for c in EXPLORATORY],
        "ablations_exploratory": ablations(tot),
        "diagnostics_exploratory": diagnostics(runs),
    }
    out = path("results", "amendment5", "analysis.json")
    out.write_text(json.dumps(res, indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)))
    print(json.dumps(res["family"], indent=1, default=str))


if __name__ == "__main__":
    main()
