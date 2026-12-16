"""Amendment 3 analysis (docs/AMENDMENT_3.md). Everything here was declared before the runs.

Fresh seeds 700-709 on VisA (DINOv2-S/14, CLIP ViT-B/16, SigLIP ViT-B/16) and fresh seeds
510-519 on MVTec AD 2 (real lighting, DINOv2). Per seed, each metric is summed over the
scenario suite; differences are paired over seeds (exact sign-flip test, 95% bootstrap interval).

  primary    operational cost, sg_review - static, DINOv2
  family     eight further comparisons, Holm-adjusted together (FAMILY below)
  replication  earlier claims re-tested on the new seeds (unadjusted, reported as replications)
  exploratory  everything else: all policies, ablations, price sensitivity

Reads results/amendment3/<part>/runs.csv (scripts/merge_amendment3.py) and writes
results/amendment3/analysis.json. Needs numpy and pandas only.

  python -m shiftguard.amendment3
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .amendment2 import SAFETY_MARGIN, SUITE, ablations, compare, operational_cost, single, totals
from .config import load_params, path
from .stats import holm, paired

PRIMARY = ("dinov2_vits14", "operational_cost", "sg_review", "static")
FAMILY = [
    ("dinov2_vits14", "operational_cost", "sg_review", "unc_review"),
    ("dinov2_vits14", "harmful_updates", "sg_review", "drift_only"),
    ("dinov2_vits14", "harmful_updates", "sg_review", "shiftguard"),  # safety kept: CI high < margin
    ("dinov2_vits14", "operational_cost", "sg_review", "ddm"),
    ("clip_vitb16", "operational_cost", "sg_review", "static"),
    ("siglip_vitb16", "operational_cost", "sg_review", "static"),
    ("siglip_vitb16", "harmful_updates", "shiftguard", "drift_only"),
    ("external", "operational_cost", "sg_review", "static"),
]
REPLICATION = [
    ("dinov2_vits14", "harmful_updates", "shiftguard", "drift_only"),
    ("dinov2_vits14", "operational_cost", "shiftguard", "static"),
    ("dinov2_vits14", "operational_cost", "sg_patience", "shiftguard"),
    ("clip_vitb16", "harmful_updates", "shiftguard", "drift_only"),
]
EXPLORATORY = [
    ("operational_cost", "sg_review", "drift_gate"),
    ("operational_cost", "sg_review", "ddm_gate"),
    ("operational_cost", "sg_review", "sg_patience"),
    ("decision_errors", "sg_review", "static"),
    ("decision_errors", "sg_review", "unc_review"),
    ("harmful_updates", "ddm", "ddm_gate"),
    ("harmful_updates", "sg_review", "ddm"),
    ("operational_cost", "unc_review", "static"),
    ("operational_cost", "drift_gate", "static"),
]
PARTS = ["dinov2_vits14", "clip_vitb16", "siglip_vitb16", "external"]


def load(part: str, seeds: list[int]) -> pd.DataFrame | None:
    f = path("results", "amendment3", part, "runs.csv")
    if not f.exists():
        return None
    r = pd.read_csv(f)
    return r[r.seed.isin(seeds)]


def sensitivity(runs: pd.DataFrame, costs: dict, scenarios: list[str]) -> list[dict]:
    r = runs[runs.scenario.isin(scenarios)]
    out = []
    for price in costs["sensitivity"]:
        c = r.apply(lambda row, pr=price: operational_cost(row, costs, pr), axis=1)
        x = r.assign(cost=c).groupby(["seed", "policy"])["cost"].sum().unstack()
        for a, b in [("sg_review", "static"), ("sg_review", "unc_review")]:
            if a in x and b in x:
                out.append({"price": price, "a": a, "b": b, **paired((x[a] - x[b]).to_numpy())})
    return out


def harm_weight_sensitivity(runs: pd.DataFrame, costs: dict, scenarios: list[str]) -> list[dict]:
    """Exploratory: the declared cost re-computed with the harmful-update weight set to 0, 10 and
    50 (declared value 25), for the comparisons a reader would check first."""
    r = runs[runs.scenario.isin(scenarios)]
    out = []
    for w in (0, 10, 50):
        c = {**costs, "harmful_update": w}
        x = r.assign(cost=r.apply(lambda row, c=c: operational_cost(row, c), axis=1))
        x = x.groupby(["seed", "policy"])["cost"].sum().unstack()
        for a, b in [
            ("sg_review", "static"),
            ("shiftguard", "static"),
            ("drift_gate", "static"),
            ("drift_only", "static"),
        ]:
            if a in x and b in x:
                out.append({"harmful_weight": w, "a": a, "b": b, **paired((x[a] - x[b]).to_numpy())})
    return out


def main() -> None:
    p = load_params()
    a3, costs = p["amendment3"], p["costs"]
    tots, res = {}, {"declared_in": "docs/AMENDMENT_3.md", "safety_margin": SAFETY_MARGIN}
    for part in PARTS:
        seeds = a3["external_seeds"] if part == "external" else a3["seeds"]
        runs = load(part, seeds)
        if runs is None or runs.empty:
            continue
        scen = sorted(runs.scenario.unique().tolist()) if part == "external" else SUITE
        tot = totals(runs, scen)
        tots[part] = tot
        res[part] = {
            "seeds": sorted(runs.seed.unique().tolist()),
            "n_seeds": int(runs.seed.nunique()),
            "scenarios": scen,
            "totals_mean": tot.groupby("policy").mean(numeric_only=True).drop(columns="seed").round(3).to_dict(),
            "sensitivity": sensitivity(runs, costs, scen),
            "harm_weight_sensitivity": harm_weight_sensitivity(runs, costs, scen),
            "exploratory": [compare(tot, *c) for c in EXPLORATORY if {c[1], c[2]} <= set(tot.policy)],
            "ablations_exploratory": ablations(tot),
        }

    def ready(c):
        return c[0] in tots and {c[2], c[3]} <= set(tots[c[0]].policy)

    if ready(PRIMARY):
        res["primary"] = {"part": PRIMARY[0], **single(tots[PRIMARY[0]], PRIMARY[1:])}
    fam = [c for c in FAMILY if ready(c)]
    res["family_complete"] = len(fam) == len(FAMILY)
    if fam:
        # Holm over the comparisons that exist; final results need all eight (family_complete)
        rows = []
        tmp = [{"part": c[0], **compare(tots[c[0]], *c[1:])} for c in fam]
        for r, pa in zip(tmp, holm([r["p_value"] for r in tmp]), strict=True):
            r["p_holm"] = pa
            r["verdict"] = "inconclusive" if pa >= 0.05 else ("first better" if r["mean_diff"] < 0 else "first worse")
            rows.append(r)
        res["family"] = rows
        s = next((r for r in rows if r["part"] == "dinov2_vits14" and r["b"] == "shiftguard"), None)
        if s is not None:
            res["safety_kept"] = bool(s["ci95_high"] < SAFETY_MARGIN)
    res["replication"] = [{"part": c[0], **single(tots[c[0]], c[1:])} for c in REPLICATION if ready(c)]
    out = path("results", "amendment3", "analysis.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)))
    short = {k: res[k] for k in ("primary", "family", "replication", "safety_kept", "family_complete") if k in res}
    print(json.dumps(short, indent=1, default=str)[:8000])


if __name__ == "__main__":
    main()
