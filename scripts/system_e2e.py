"""End-to-end check of the shipped system (docs/SYSTEM_E2E.md): the streaming controller on the VisA
streams with its promotion check set to the old tuned gate, the shipped update check (period-just-past
fallback) and the update check on the coming batches.

    PYTHONPATH=src python scripts/system_e2e.py 9100 9101 ...   # writes results/system_e2e/
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from shiftguard.config import load_params, path
from shiftguard.simulate import SCENARIOS, available_backbone, build_world, frozen_params, make_stream, run_policy

GATES = ("tuned", "update_check", "served")
KEYS = ("operational_cost", "harmful_updates", "promotions", "blocked", "rollbacks", "retrains", "verified_labels")


def splits_for(seeds: list[int]) -> None:
    """Fresh, leakage-audited splits for seeds no stage has used, as every amendment made its own."""
    from shiftguard.data import leakage_audit, make_splits

    p = load_params()
    proc = path(p["data"]["processed_dir"], "x").parent
    f = proc / "splits_system.csv"
    have = pd.read_csv(f) if f.exists() else None
    if have is not None and all(f"seed_{s}" in have for s in seeds):
        return
    man = pd.read_csv(proc / "manifest.csv")
    groups = pd.read_csv(proc / "groups.csv")["group"].to_numpy()
    s = make_splits(man, p["data"]["fractions"], seeds, groups)
    audit = leakage_audit(man, s, np.load(proc / "images.npy", mmap_mode="r"))
    if not audit["passed"]:
        raise RuntimeError("leakage audit failed")
    s.to_csv(f, index=False)


def one(args) -> list[dict]:
    seed, gate = args
    p = frozen_params(load_params())
    sv = p["serving"]
    if gate != "tuned":
        g = p["controller"]["gate"]
        g.update(mode="update_check", check_on=sv["check_on"], served_label_delay=sv["served_label_delay"])
        g["served_batches"] = sv["served_batches"]
        if gate == "served":
            g.update(check_on="served", served_label_delay=0)
    w = build_world(p, available_backbone(p), seed)
    out = []
    for sc in SCENARIOS:
        s, _ = run_policy(w, make_stream(w, sc, seed), sc, "shiftguard", seed)
        out.append({"seed": seed, "gate": gate, "scenario": sc, **{k: s[k] for k in KEYS}})
    return out


def main(seeds: list[int]) -> dict:
    splits_for(seeds)
    with ProcessPoolExecutor(4) as ex:
        rows = [r for part in ex.map(one, [(s, g) for s in seeds for g in GATES]) for r in part]
    df = pd.DataFrame(rows)
    out = path("results", "system_e2e", "x").parent
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{min(seeds)}-{max(seeds)}"
    df.to_csv(out / f"runs_{tag}.csv", index=False)
    summ = {
        g: {
            "runs": int(len(d)),
            "cost_per_run": round(float(d.operational_cost.mean()), 3),
            **{k: int(d[k].sum()) for k in KEYS[1:]},
        }
        for g, d in df.groupby("gate")
    }
    (out / f"summary_{tag}.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=1))
    return summ


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]])
