"""Post-hoc analyses of the Amendment 2 runs. NOT pre-registered.

Written after the pre-registered analysis (src/shiftguard/amendment2.py) had been run and read.
Every comparison here is exploratory, reported with unadjusted p-values, and must not be cited
as a confirmatory finding. It reads the committed per-run CSVs and refits nothing.

  PYTHONPATH=src python scripts/posthoc_amendment2.py

Questions asked, and why:
  1. How much of drift_only's harm does the gate alone remove? (drift_gate vs drift_only, same
     aggressive trigger, with and without label matching.) The ablation sg_no_gate cannot answer
     this, because the full controller rarely tries to promote.
  2. Is the controller without its investigate rule cheaper than never updating?
     (sg_no_investigate vs static.) Asked because the ablation table showed R5 carries the cost.
  3. Where does the waiting period save cost and where does it lose decisions?
     (sg_patience vs shiftguard, per scenario.)
  4. Added after reading the CLIP results, where drift-triggered retraining through the gate had
     the lowest mean cost: is drift_gate cheaper than static or unc_review, and how much accuracy
     does retraining recover (drift_only vs static, errors)?
Results go to results/amendment2/posthoc.json.
"""

import json

import numpy as np
import pandas as pd

from shiftguard.amendment2 import SUITE, load, totals
from shiftguard.config import load_params, path
from shiftguard.stats import paired

QUESTIONS = [
    ("harmful_updates", "drift_gate", "drift_only"),
    ("harmful_updates", "drift_gate_m", "drift_only_m"),
    ("operational_cost", "drift_gate", "drift_only"),
    ("operational_cost", "sg_no_investigate", "static"),
    ("decision_errors", "sg_no_investigate", "static"),
    ("harmful_updates", "sg_no_investigate", "static"),
    ("decision_errors", "sg_patience", "shiftguard"),
    # added after reading the CLIP results, where drift_gate had the lowest mean cost
    ("operational_cost", "drift_gate", "static"),
    ("operational_cost", "drift_gate", "unc_review"),
    ("decision_errors", "drift_only", "static"),
]


def cmp(tot: pd.DataFrame, metric: str, a: str, b: str) -> dict:
    x = tot.pivot_table(index="seed", columns="policy", values=metric)
    return {"metric": metric, "a": a, "b": b, **paired((x[a] - x[b]).dropna().to_numpy())}


def main() -> None:
    a2 = load_params()["amendment2"]
    out: dict = {"status": "post hoc, exploratory, unadjusted p-values; not pre-registered"}
    for backbone in a2["backbones"]:
        runs = load(backbone, a2["seeds"])
        if runs is None or runs.empty:
            continue
        tot = totals(runs, SUITE)
        block = {"comparisons": [cmp(tot, *q) for q in QUESTIONS if {q[1], q[2]} <= set(tot.policy)]}
        per = []
        for sc in SUITE:
            t = totals(runs, [sc])
            for m in ("operational_cost", "decision_errors", "verified_labels"):
                per.append({"scenario": sc, **cmp(t, m, "sg_patience", "shiftguard")})
        block["sg_patience_vs_shiftguard_by_scenario"] = per
        out[backbone] = block
    f = path("results", "amendment2", "posthoc.json")
    f.write_text(json.dumps(out, indent=1, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)))
    for bk, blk in out.items():
        if not isinstance(blk, dict):
            continue
        print("==", bk)
        for r in blk["comparisons"]:
            print(
                f"  {r['metric']:17} {r['a']:>18} - {r['b']:<13} {r['mean_diff']:+8.1f} "
                f"[{r['ci95_low']:+.1f},{r['ci95_high']:+.1f}] p={r['p_value']:.3f} {r['seeds_first_lower']}/{r['n_seeds']}"
            )
        for r in blk["sg_patience_vs_shiftguard_by_scenario"]:
            print(f"  {r['scenario']:28} {r['metric']:17} {r['mean_diff']:+8.1f} p={r['p_value']:.3f}")


if __name__ == "__main__":
    main()
