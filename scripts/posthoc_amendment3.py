"""Post hoc comparisons on the Amendment 3 runs (NOT pre-registered; asked after reading the
declared results, unadjusted, labelled post hoc wherever they are cited).

  PYTHONPATH=src python scripts/posthoc_amendment3.py   -> results/amendment3/posthoc.json
"""

import json
from pathlib import Path

import pandas as pd

from shiftguard.amendment2 import SUITE, compare, totals

ASKED = [
    # Does the controller's retraining add anything over widened review alone, per backbone?
    ("operational_cost", "sg_review", "unc_review"),
    ("decision_errors", "sg_review", "unc_review"),
]
out = {"note": "post hoc, not pre-registered, unadjusted"}
for part in ("dinov2_vits14", "clip_vitb16", "siglip_vitb16"):
    f = Path("results/amendment3", part, "runs.csv")
    if f.exists():
        tot = totals(pd.read_csv(f), SUITE)
        out[part] = {"comparisons": [compare(tot, *c) for c in ASKED]}
Path("results/amendment3/posthoc.json").write_text(json.dumps(out, indent=2, default=float))
print(json.dumps(out, indent=1, default=float)[:2000])
