"""Amendment 6 analysis (docs/AMENDMENT_6.md): the controller with the combined drift trigger
(K-S rule OR nearest-neighbour test), fresh seeds 1000-1009, on Real-IAD, VisA, MVTec AD 2 and
KSDD2. Declared before the runs: family A (Real-IAD, four tests, as Amendment 5) and family B
(six tests: do the earlier safety and cost claims survive on VisA, MVTec AD 2 and KSDD2), each
Holm-adjusted on its own, plus a descriptive check of how often the trigger fires.

Reads results/amendment6/<data>/runs.csv and trigger.json (scripts/merge_amendment6.py), writes
results/amendment6/analysis.json.

  python -m shiftguard.amendment6
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .amendment2 import SUITE, ablations, compare, family, totals, verdict
from .config import load_params, path
from .simulate import EXTERNAL_SCENARIOS
from .stats import holm

DATA = {"realiad": EXTERNAL_SCENARIOS, "visa": SUITE, "mvtec2": EXTERNAL_SCENARIOS, "ksdd2": SUITE}
FAMILY_A = [
    ("harmful_updates", "shiftguard", "drift_only"),
    ("operational_cost", "sg_review", "static"),
    ("operational_cost", "sg_review", "unc_review"),
    ("harmful_updates", "sg_review", "drift_only"),
]
FAMILY_B = [
    (d, m, a, b)
    for d in ("visa", "mvtec2", "ksdd2")
    for m, a, b in [("harmful_updates", "shiftguard", "drift_only"), ("operational_cost", "sg_review", "static")]
]
EXPLORATORY = [
    ("operational_cost", "shiftguard", "static"),
    ("operational_cost", "sg_patience", "static"),
    ("operational_cost", "sg_review", "ddm"),
    ("operational_cost", "drift_gate", "static"),
    ("decision_errors", "sg_review", "static"),
    ("harmful_updates", "ddm", "ddm_gate"),
]
# added after seeing the results (labelled post hoc): does retraining add anything over widened review?
POST_HOC = [
    ("operational_cost", "sg_review", "unc_review"),
    ("decision_errors", "sg_review", "unc_review"),
    ("operational_cost", "drift_only", "static"),
]
CATCH, NOISY = 0.5, 0.05  # declared in docs/AMENDMENT_6.md, section 4


def load(data: str, seeds: list[int]) -> pd.DataFrame | None:
    f = path("results", "amendment6", data, "runs.csv")
    if not f.exists():
        return None
    runs = pd.read_csv(f)
    return runs[runs.seed.isin(seeds)]


def retrains(runs: pd.DataFrame) -> dict:
    per_seed = runs.groupby(["policy", "seed"])[["retrains", "promotions"]].sum().groupby("policy").mean()
    return {
        "retrains_per_seed": per_seed["retrains"].round(2).to_dict(),
        "promotions_per_seed": per_seed["promotions"].round(2).to_dict(),
    }


def main() -> None:
    p = load_params()
    seeds = p["amendment6"]["seeds"]
    res: dict = {"declared_in": "docs/AMENDMENT_6.md", "seeds": seeds, "parts": {}}
    tots = {}
    for data, scen in DATA.items():
        runs = load(data, seeds)
        if runs is None:
            continue
        tot = totals(runs, scen)
        tots[data] = tot
        trig = json.loads(path("results", "amendment6", data, "trigger.json").read_text())
        part = {
            "n_seeds": int(runs.seed.nunique()),
            "scenarios": scen,
            "totals_mean": tot.groupby("policy").mean(numeric_only=True).drop(columns="seed").round(3).to_dict(),
            "trigger": trig,
            "too_noisy": bool(trig["pre_change_flagged_share"] > NOISY),
            "exploratory": [compare(tot, *c) for c in EXPLORATORY],
            "post_hoc": [compare(tot, *c) for c in POST_HOC],
            "ablations_exploratory": ablations(tot),
            **retrains(runs),
        }
        if data == "realiad":
            part["catches_camera_change"] = bool(trig["post_change_flagged_share"] >= CATCH)
            st = runs[runs.policy == "static"].groupby("scenario").post_change_oracle_ba.mean()
            part["static_balanced_accuracy_reference_views"] = round(float(st["ext_stable"]), 4)
            part["static_balanced_accuracy_after_camera_change"] = round(float(st["real_lighting"]), 4)
            m = tot.groupby("policy").operational_cost.mean()
            part["sg_review_saving_share_of_static_cost"] = round(float(1 - m["sg_review"] / m["static"]), 4)
        res["parts"][data] = part
    if "realiad" in tots:
        res["family_A"] = family(tots["realiad"], FAMILY_A)
    if all(d in tots for d in ("visa", "mvtec2", "ksdd2")):
        rows = [{"part": d, **compare(tots[d], m, a, b)} for d, m, a, b in FAMILY_B]
        for r, pa in zip(rows, holm([r["p_value"] for r in rows]), strict=True):
            r["p_holm"] = pa
            r["verdict"] = verdict(pa, r["mean_diff"])
        res["family_B"] = rows
    res["complete"] = set(tots) == set(DATA)
    out = path("results", "amendment6", "analysis.json")
    out.write_text(json.dumps(res, indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)))
    print(json.dumps({k: res.get(k) for k in ("family_A", "family_B")}, indent=1, default=str))


if __name__ == "__main__":
    main()
