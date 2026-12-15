"""Amendment 1 analysis (docs/AMENDMENT_1.md). Everything here was declared before the runs.

  confirmatory  VisA, seeds 400-409, the ten-scenario suite, per-seed sums; one primary
                comparison and a Holm family of nine key secondaries
  pareto        non-dominated policies on (decision errors, harmful updates, verified labels)
  loco          leave-one-category-out, unit = category (n = 6); Holm family of three
  external      MVTec AD 2 real lighting, seeds 500-509; Holm family of three
  sensitivity   operational cost with the label/review price set to 0, 0.05 and 0.2 (exploratory)

Writes results/amendment1/analysis.json; shiftguard.report renders it.

  python -m shiftguard.analysis
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import load_params, path
from .simulate import SCENARIOS, operational_cost
from .stats import holm, paired

METRICS = ["operational_cost", "decision_errors", "harmful_updates", "unnecessary_retrains", "verified_labels"]
METRICS += ["reviewed_items"]

# declared comparisons: (metric, a, b); negative mean difference favours `a`
PRIMARY = ("harmful_updates", "shiftguard", "drift_only")
SECONDARY = [
    ("operational_cost", "shiftguard", "static"),
    ("operational_cost", "shiftguard", "drift_gate_m"),
    ("operational_cost", "shiftguard", "periodic_m"),
    ("operational_cost", "shiftguard", "shadow_m"),
    ("operational_cost", "shiftguard", "unc_review"),
    ("operational_cost", "sg_budget", "shiftguard"),
    ("operational_cost", "sg_budget", "static"),
    ("decision_errors", "shiftguard", "static"),
    ("harmful_updates", "shiftguard", "drift_gate_m"),
]
SMALL_FAMILY = [  # LOCO and external
    ("harmful_updates", "shiftguard", "drift_only"),
    ("operational_cost", "shiftguard", "static"),
    ("operational_cost", "sg_budget", "static"),
]
PARETO_AXES = ["decision_errors", "harmful_updates", "verified_labels"]


def totals(runs: pd.DataFrame, scenarios: list[str], unit: str = "seed") -> pd.DataFrame:
    r = runs[runs.scenario.isin(scenarios)]
    return r.groupby([unit, "policy"])[METRICS].sum().reset_index()


def compare(tot: pd.DataFrame, metric: str, a: str, b: str, unit: str = "seed") -> dict:
    x = tot.pivot_table(index=unit, columns="policy", values=metric)
    d = (x[a] - x[b]).dropna().to_numpy()
    return {"metric": metric, "a": a, "b": b, **paired(d)}


def verdict(p_adj: float, mean: float) -> str:
    if p_adj >= 0.05:
        return "inconclusive"
    return "first better" if mean < 0 else "first worse"


def family(tot: pd.DataFrame, comps: list[tuple], unit: str = "seed") -> list[dict]:
    rows = [compare(tot, m, a, b, unit) for m, a, b in comps]
    for r, pa in zip(rows, holm([r["p_value"] for r in rows]), strict=True):
        r["p_holm"] = pa
        r["verdict"] = verdict(pa, r["mean_diff"])
    return rows


def pareto(tot: pd.DataFrame) -> list[dict]:
    """Per-policy means over units; a policy is on the front if no other policy is at least as
    good on all three axes and strictly better on one."""
    m = tot.groupby("policy")[PARETO_AXES].mean()
    out = []
    for pol, row in m.iterrows():
        dominated_by = [q for q, o in m.iterrows() if q != pol and (o <= row).all() and (o < row).any()]
        out.append({"policy": pol, **{k: float(row[k]) for k in PARETO_AXES}, "dominated_by": dominated_by})
    return out


def sensitivity(runs: pd.DataFrame, scenarios: list[str], costs: dict) -> list[dict]:
    out = []
    r = runs[runs.scenario.isin(scenarios)]
    for price in costs["sensitivity"]:
        c = r.apply(lambda row, pr=price: operational_cost(row, costs, pr, pr), axis=1)
        t = r.assign(cost=c).groupby(["seed", "policy"])["cost"].sum().reset_index()
        x = t.pivot_table(index="seed", columns="policy", values="cost")
        for a, b in [("shiftguard", "static"), ("sg_budget", "static"), ("shiftguard", "drift_only")]:
            if a in x and b in x:
                out.append({"price": price, "a": a, "b": b, **paired((x[a] - x[b]).to_numpy())})
    return out


def main() -> None:
    p = load_params()
    res: dict = {"declared_in": "docs/AMENDMENT_1.md"}
    stream = path("results", "stream", "stream_runs.csv")
    if stream.exists():
        runs = pd.read_csv(stream)
        runs = runs[runs.seed.isin(p["seeds"])]
    if stream.exists() and len(runs) and "operational_cost" in runs:
        tot = totals(runs, SCENARIOS)
        res["confirmatory"] = {
            "seeds": p["seeds"],
            "suite": SCENARIOS,
            "primary": {**compare(tot, *PRIMARY), "verdict": None},
            "secondary": family(tot, SECONDARY),
            "totals_mean": tot.groupby("policy")[METRICS].mean().round(3).to_dict(),
            "totals_std": tot.groupby("policy")[METRICS].std().round(3).to_dict(),
        }
        pr = res["confirmatory"]["primary"]
        pr["verdict"] = verdict(pr["p_value"], pr["mean_diff"])
        res["pareto"] = pareto(tot)
        res["sensitivity"] = sensitivity(runs, SCENARIOS, p["costs"])
    loco = sorted(path("results", "loco", "x").parent.glob("*/loco_runs.csv"))
    if loco:
        lr = pd.concat([pd.read_csv(f) for f in loco], ignore_index=True)
        # one value per category: the mean over seeds of the per-seed suite totals
        per_seed = lr[lr.scenario.isin(SCENARIOS)].groupby(["held_out", "seed", "policy"])[METRICS].sum()
        per_cat = per_seed.groupby(["held_out", "policy"]).mean().reset_index()
        sel = {f.parent.name: json.loads((f.parent / "selected.json").read_text()) for f in loco}
        res["loco"] = {
            "categories": sorted(per_cat.held_out.unique().tolist()),
            "family": family(per_cat, SMALL_FAMILY, unit="held_out"),
            "per_category": per_cat.to_dict(orient="records"),
            "distinct_image_share": lr.groupby("held_out").distinct_image_share.mean().round(3).to_dict(),
            # with n = 6 units the smallest exact two-sided p is 2/64; Holm over three multiplies the
            # smallest p by three, so no LOCO comparison can reach a corrected p below 0.05
            "smallest_attainable_holm_p": 3 * 2 / 2**6,
            "selected": {
                k: {"controller": v["controller"], "periodic_every": v["periodic_every"]} for k, v in sel.items()
            },
        }
    ext = path("results", "external", "external_runs.csv")
    if ext.exists():
        er = pd.read_csv(ext)
        er = er[er.seed.isin(p["external"]["seeds"])]
        scen = sorted(er.scenario.unique().tolist())
        et = totals(er, scen)
        res["external"] = {
            "seeds": p["external"]["seeds"],
            "scenarios": scen,
            "family": family(et, SMALL_FAMILY),
            "totals": et.groupby("policy")[METRICS].mean().round(3).to_dict(),
            "distinct_image_share": float(er.distinct_image_share.mean()),
        }
    out = path("results", "amendment1", "analysis.json")
    out.write_text(json.dumps(res, indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)))
    print(json.dumps({k: v for k, v in res.items() if k != "pareto"}, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
