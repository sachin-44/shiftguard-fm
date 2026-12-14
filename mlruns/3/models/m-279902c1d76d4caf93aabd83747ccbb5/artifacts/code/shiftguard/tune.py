"""Stage `tune`: choose the controller thresholds on TUNING scenarios only, then freeze them.

The tuning set uses its own seeds (different splits and streams) and different scenario
strengths and timing (params.yaml: tuning.stream). The test seeds and test scenarios in
`params.yaml: seeds` and `stream` are never touched here. The cost function is declared in
params.yaml before tuning: decision errors + 25 x harmful updates + 10 x unnecessary retrains,
summed over the six scenarios and averaged over the tuning seeds.

Writes results/tuning/grid.csv (every configuration) and results/tuning/selected.json (the
frozen thresholds that the `stream` and `registry` stages load), and results/tuning/policy_check.csv
(the frozen controller with and without the label-quality rule, and the two baselines, on the
tuning scenarios).
"""

from __future__ import annotations

import copy
import itertools
import json

import pandas as pd

from .config import load_params, path
from .simulate import TUNING_SCENARIOS, available_backbone, build_world, make_stream, run_policy


def _set(cfg: dict, key: str, value) -> None:
    *parents, leaf = key.split(".")
    for k in parents:
        cfg = cfg[k]
    cfg[leaf] = value


def evaluate(p: dict, backbone: str, overrides: dict, seed: int, policy: str | None = None) -> dict:
    q = copy.deepcopy(p)
    q["stream"].update(p["tuning"]["stream"])
    for k, v in overrides.items():
        _set(q["controller"], k, v)
    world = build_world(q, backbone, seed)
    w = p["tuning"]["cost"]
    tot = {"decision_errors": 0, "harmful_updates": 0, "unnecessary_retrains": 0}
    per_scenario = {}
    for scenario in TUNING_SCENARIOS:
        out, _ = run_policy(world, make_stream(world, scenario, seed), scenario, policy or p["tuning"]["policy"], seed)
        per_scenario[scenario] = out
        for k in tot:
            tot[k] += out[k]
    cost = (
        w["decision_error"] * tot["decision_errors"]
        + w["harmful_update"] * tot["harmful_updates"]
        + w["unnecessary_retrain"] * tot["unnecessary_retrains"]
    )
    row = {**overrides, "seed": seed, **tot, "cost": cost}
    if policy is not None:
        c = per_scenario["contaminated"]
        row |= {
            "policy": policy,
            "contaminated_decision_errors": c["decision_errors"],
            "contaminated_harmful_updates": c["harmful_updates"],
            "contaminated_unnecessary_retrains": c["unnecessary_retrains"],
            "contaminated_blocked": c["blocked"],
        }
    return row


def main() -> None:
    from joblib import Parallel, delayed

    p = load_params()
    backbone = available_backbone(p)
    grid = p["tuning"]["grid"]
    keys = list(grid)
    configs = [dict(zip(keys, vals, strict=True)) for vals in itertools.product(*(grid[k] for k in keys))]
    jobs = [(c, s) for c in configs for s in p["tuning"]["seeds"]]
    rows = Parallel(n_jobs=4)(delayed(evaluate)(p, backbone, c, s) for c, s in jobs)
    df = pd.DataFrame(rows)
    summary = df.groupby(keys, sort=False)[["cost", "decision_errors", "harmful_updates", "unnecessary_retrains"]]
    summary = summary.mean().reset_index().sort_values("cost", kind="stable")
    out = path("results", "tuning", "x").parent
    summary.to_csv(out / "grid.csv", index=False)
    best = summary.iloc[0]
    selected = {
        "backbone": backbone,
        "controller": {k: (float(best[k]) if isinstance(grid[k][0], float) else best[k]) for k in keys},
        "tuning_cost": float(best["cost"]),
        "n_configs": len(configs),
        "tuning_seeds": p["tuning"]["seeds"],
    }
    (out / "selected.json").write_text(json.dumps(selected, indent=2, default=float))

    # validate the label-quality rule on the tuning scenarios (with the frozen thresholds):
    # the same controller with and without rule R2, plus the two baselines
    policies = ["static", "drift_only", "shiftguard", "sg_no_label_check"]
    rows = Parallel(n_jobs=4)(
        delayed(evaluate)(p, backbone, selected["controller"], s, pol) for pol in policies for s in p["tuning"]["seeds"]
    )
    val = pd.DataFrame(rows).drop(columns=keys + ["seed"]).groupby("policy", sort=False).mean().reset_index()
    val.to_csv(out / "policy_check.csv", index=False)
    print(json.dumps(selected, indent=2, default=float))


if __name__ == "__main__":
    main()
