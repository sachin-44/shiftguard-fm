"""Stage `tune`: choose the controller thresholds on TUNING scenarios only, then freeze them.

The tuning set uses its own seeds (different splits and streams) and different scenario
strengths and timing (params.yaml: tuning.stream). The test seeds and test scenarios in
`params.yaml: seeds` and `stream` are never touched here. The cost function is declared in
params.yaml before tuning: decision errors + 25 x harmful updates + 10 x unnecessary retrains,
summed over the six scenarios and averaged over the tuning seeds.

Writes results/tuning/grid.csv (every configuration) and results/tuning/selected.json (the
frozen thresholds that the `stream` and `registry` stages load).
"""

from __future__ import annotations

import copy
import itertools
import json

import pandas as pd

from .config import load_params, path
from .simulate import SCENARIOS, available_backbone, build_world, make_stream, run_policy


def _set(cfg: dict, key: str, value) -> None:
    *parents, leaf = key.split(".")
    for k in parents:
        cfg = cfg[k]
    cfg[leaf] = value


def evaluate(p: dict, backbone: str, overrides: dict, seed: int) -> dict:
    q = copy.deepcopy(p)
    q["stream"].update(p["tuning"]["stream"])
    for k, v in overrides.items():
        _set(q["controller"], k, v)
    world = build_world(q, backbone, seed)
    w = p["tuning"]["cost"]
    tot = {"decision_errors": 0, "harmful_updates": 0, "unnecessary_retrains": 0}
    for scenario in SCENARIOS:
        out, _ = run_policy(world, make_stream(world, scenario, seed), scenario, p["tuning"]["policy"], seed)
        for k in tot:
            tot[k] += out[k]
    cost = (
        w["decision_error"] * tot["decision_errors"]
        + w["harmful_update"] * tot["harmful_updates"]
        + w["unnecessary_retrain"] * tot["unnecessary_retrains"]
    )
    return {**overrides, "seed": seed, **tot, "cost": cost}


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
    print(json.dumps(selected, indent=2, default=float))


if __name__ == "__main__":
    main()
