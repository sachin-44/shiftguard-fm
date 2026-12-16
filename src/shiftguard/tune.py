"""Stage `tune`: choose the controller thresholds on TUNING scenarios only, then freeze them.

The tuning set uses its own seeds (different splits and streams) and different scenario
strengths and timing (params.yaml: tuning.stream). The test seeds and test scenarios are never
touched here. Amendment 1 (docs/AMENDMENT_1.md):
  - the cost is the declared operational cost (params.yaml: costs), which now also prices
    verified labels and human reviews;
  - a strong tuning-only shift (`noise`) joins the tuning scenarios;
  - the grid is wider, and if the optimum sits on an edge of the grid, that parameter is
    extended by one step in that direction once (declared before running; reported);
  - the periodic-retraining baseline gets its interval K tuned on the same seeds and cost.

Writes results/tuning/grid.csv (every configuration), results/tuning/selected.json (the frozen
thresholds and K that later stages load) and results/tuning/policy_check.csv.

  python -m shiftguard.tune                         # main tuning (all six VisA categories)
  python -m shiftguard.tune --exclude-category pcb1 # leave-one-category-out fold
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json

import pandas as pd

from .config import load_params, path
from .simulate import available_backbone, build_world, make_stream, run_policy


def _set(cfg: dict, key: str, value) -> None:
    *parents, leaf = key.split(".")
    for k in parents:
        cfg = cfg[k]
    cfg[leaf] = value


def evaluate(
    p: dict, backbone: str, overrides: dict, seed: int, policy: str | None = None, categories=None, periodic=None
) -> dict:
    q = copy.deepcopy(p)
    q["stream"].update(p["tuning"]["stream"])
    for k, v in overrides.items():
        _set(q["controller"], k, v)
    world = build_world(q, backbone, seed, categories)
    pol = policy or p["tuning"]["policy"]
    keys = ["operational_cost", "decision_errors", "harmful_updates", "unnecessary_retrains", "verified_labels"]
    keys.append("reviewed_items")
    tot = dict.fromkeys(keys, 0.0)
    for scenario in p["tuning"]["scenarios"]:
        out, _ = run_policy(world, make_stream(world, scenario, seed), scenario, pol, seed, periodic_every=periodic)
        for k in tot:
            tot[k] += out[k]
    row = {**overrides, "seed": seed, **tot, "cost": tot["operational_cost"]}
    if policy is not None:
        row["policy"] = policy
    if periodic is not None:
        row["periodic_every"] = periodic
    return row


def _grid_rows(p, backbone, grid, categories, n_jobs):
    from joblib import Parallel, delayed

    keys = list(grid)
    configs = [dict(zip(keys, vals, strict=True)) for vals in itertools.product(*(grid[k] for k in keys))]
    jobs = [(c, s) for c in configs for s in p["tuning"]["seeds"]]
    rows = Parallel(n_jobs=n_jobs)(delayed(evaluate)(p, backbone, c, s, None, categories) for c, s in jobs)
    return pd.DataFrame(rows)


def _summary(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    cols = ["cost", "decision_errors", "harmful_updates", "unnecessary_retrains", "verified_labels", "reviewed_items"]
    s = df.groupby(keys, sort=False)[cols].mean().reset_index()
    return s.sort_values("cost", kind="stable")


def tune(p: dict, backbone: str, categories=None, n_jobs: int = 4) -> tuple[dict, pd.DataFrame]:
    from joblib import Parallel, delayed

    grid = {k: list(v) for k, v in p["tuning"]["grid"].items()}
    keys = list(grid)
    df = _grid_rows(p, backbone, grid, categories, n_jobs)
    summary = _summary(df, keys)
    best = summary.iloc[0]
    extended = {}
    if p["tuning"].get("extend_edges_once"):
        # declared rule: an optimum on the edge of the grid extends that parameter one step once
        for k in keys:
            vals = sorted(grid[k])
            step = vals[1] - vals[0]
            if best[k] == vals[0] or best[k] == vals[-1]:
                new = round(best[k] - step if best[k] == vals[0] else best[k] + step, 6)
                if k == "perf_drop" and new <= 0:
                    continue
                extended[k] = new
                grid[k] = sorted(vals + [new])
        if extended:
            extra = _grid_rows(p, backbone, grid, categories, n_jobs)
            done = set(map(tuple, df[keys].to_numpy()))
            extra = extra[[tuple(r) not in done for r in extra[keys].to_numpy()]]
            df = pd.concat([df, extra], ignore_index=True)
            summary = _summary(df, keys)
            best = summary.iloc[0]
    interior = {k: bool(min(grid[k]) < best[k] < max(grid[k])) for k in keys}
    controller = {k: float(best[k]) for k in keys}

    # periodic baseline: its interval K tuned on the same seeds, scenarios and cost
    ks = p["tuning"]["periodic_every"]
    prow = Parallel(n_jobs=n_jobs)(
        delayed(evaluate)(p, backbone, controller, s, "periodic", categories, k)
        for k in ks
        for s in p["tuning"]["seeds"]
    )
    pdf = pd.DataFrame(prow).groupby("periodic_every")["cost"].mean().sort_values(kind="stable")
    selected = {
        "backbone": backbone,
        "controller": controller,
        "tuning_cost": float(best["cost"]),
        "n_configs": int(len(summary)),
        "grid": grid,
        "extended_once": extended,
        "optimum_interior": interior,
        "periodic_every": int(pdf.index[0]),
        "periodic_costs": {int(k): float(v) for k, v in pdf.items()},
        "tuning_seeds": p["tuning"]["seeds"],
        "tuning_scenarios": p["tuning"]["scenarios"],
        "categories": categories or p["data"]["categories"],
    }
    return selected, summary


def main() -> None:
    from joblib import Parallel, delayed

    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude-category", default=None, help="leave-one-category-out fold")
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--backbone", default=None, help="tune on another backbone's features (Amendment 2: CLIP)")
    ap.add_argument("--out", default="results/tuning", help="output directory")
    a = ap.parse_args()
    p = load_params()
    backbone = a.backbone or available_backbone(p)
    cats = None
    out = path(a.out, "x").parent
    if a.exclude_category:
        cats = [c for c in p["data"]["categories"] if c != a.exclude_category]
        out = path("results", "loco", a.exclude_category, "x").parent
    selected, summary = tune(p, backbone, cats, a.n_jobs)
    summary.to_csv(out / "grid.csv", index=False)
    (out / "selected.json").write_text(json.dumps(selected, indent=2, default=float))
    print(json.dumps(selected, indent=2, default=float))
    if a.exclude_category:
        return

    # the frozen controller and the baselines on the tuning scenarios (for the record)
    policies = ["static", "drift_only", "drift_gate", "periodic", "shadow", "unc_review", "shiftguard", "sg_budget"]
    policies += ["sg_patience"]
    rows = Parallel(n_jobs=a.n_jobs)(
        delayed(evaluate)(p, backbone, selected["controller"], s, pol, None, selected["periodic_every"])
        for pol in policies
        for s in p["tuning"]["seeds"]
    )
    keys = list(selected["controller"])
    val = pd.DataFrame(rows).drop(columns=keys + ["seed", "periodic_every"]).groupby("policy", sort=False).mean()
    val.reset_index().to_csv(out / "policy_check.csv", index=False)


if __name__ == "__main__":
    main()
