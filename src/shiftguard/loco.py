"""Leave-one-category-out analysis (Amendment 1, docs/AMENDMENT_1.md, section 6).

For a held-out VisA category c:
  1. tune the three controller thresholds and the periodic interval exactly as the main `tune`
     stage does (same grid, cost, tuning seeds and tuning stream), on a world WITHOUT c;
  2. freeze them and run the LOCO policies on a world that contains ONLY c, on the amendment's
     confirmatory seeds (400-409).
The unit of analysis is the category (n = 6); see shiftguard.analysis.loco_section.

  python -m shiftguard.loco --category pcb1
"""

from __future__ import annotations

import argparse
import json

from .config import load_params, path
from .simulate import available_backbone, frozen_params, run_many, summarise
from .tune import tune

LOCO_POLICIES = ["static", "drift_only", "drift_gate", "shiftguard", "sg_budget"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True)
    ap.add_argument("--n-jobs", type=int, default=4)
    a = ap.parse_args()
    p = load_params()
    cats = p["data"]["categories"]
    if a.category not in cats:
        raise SystemExit(f"unknown category {a.category}; one of {cats}")
    backbone = available_backbone(p)
    train_cats = [c for c in cats if c != a.category]
    out = path("results", "loco", a.category, "x").parent
    selected, grid = tune(p, backbone, train_cats, a.n_jobs)
    grid.to_csv(out / "grid.csv", index=False)
    (out / "selected.json").write_text(json.dumps(selected, indent=2, default=float))
    q = frozen_params(p, selected)
    df, _ = run_many(q, backbone, p["loco"]["seeds"], a.n_jobs, categories=[a.category], policies=LOCO_POLICIES)
    df["held_out"] = a.category
    df.to_csv(out / "loco_runs.csv", index=False)
    summarise(df).to_csv(out / "loco_summary.csv", index=False)
    print(summarise(df).to_string())


if __name__ == "__main__":
    main()
