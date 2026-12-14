"""Stage `check`: a fresh, pre-registered test of the label-quality rule (R2).

R2 and the gate's recent-window noise check were designed after looking at the contaminated
test scenario. This stage tests them on settings fixed in params.yaml (`check:`) BEFORE any
run: new seeds (new splits and streams) and two contamination rates never used for design or
tuning. Thresholds stay frozen (results/tuning/selected.json); nothing here feeds back into
any choice.

Writes results/check/check_runs.csv and results/check/check_summary.csv.
"""

from __future__ import annotations

import copy

import pandas as pd

from .config import load_params, path
from .simulate import available_backbone, build_world, frozen_params, make_stream, run_policy, summarise


def run(p: dict, backbone: str, contamination: float, seed: int) -> list[dict]:
    q = copy.deepcopy(p)
    q["stream"]["contamination"] = contamination
    world = build_world(q, backbone, seed)
    scenario = p["check"]["scenario"]
    stream = make_stream(world, scenario, seed)
    rows = []
    for policy in p["check"]["policies"]:
        out, _ = run_policy(world, stream, scenario, policy, seed)
        rows.append({**out, "contamination": contamination})
    return rows


def main() -> None:
    from joblib import Parallel, delayed

    p = frozen_params(load_params())
    backbone = available_backbone(p)
    c = p["check"]
    jobs = [(k, s) for k in c["contamination"] for s in c["seeds"]]
    rows = [r for rs in Parallel(n_jobs=4)(delayed(run)(p, backbone, k, s) for k, s in jobs) for r in rs]
    df = pd.DataFrame(rows)
    out = path("results", "check", "x").parent
    df.to_csv(out / "check_runs.csv", index=False)
    parts = []
    for k, g in df.groupby("contamination", sort=False):
        s = summarise(g)
        s.insert(0, "contamination", k)
        parts.append(s)
    summary = pd.concat(parts, ignore_index=True)
    summary.to_csv(out / "check_summary.csv", index=False)
    cols = ["contamination", "policy", "decision_errors", "harmful_updates", "unnecessary_retrains", "label_alerts"]
    print(summary[[c for c in cols if c in summary]].to_string(index=False))


if __name__ == "__main__":
    main()
