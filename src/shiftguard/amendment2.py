"""Amendment 2 analysis (docs/AMENDMENT_2.md). Everything here was declared before the runs.

  dinov2     VisA, DINOv2-S/14, fresh seeds 600-609, the ten-scenario suite, per-seed sums:
             one primary comparison (sg_patience vs shiftguard, operational cost), a Holm family
             of six, and the Amendment 1 primary re-tested on the new seeds (replication)
  clip       the same suite and seeds with CLIP ViT-B/16 features (thresholds re-tuned on the
             tuning seeds by the unchanged tune stage): a Holm family of four
  external   MVTec AD 2 real lighting, seeds 500-509 (exploratory only: these seeds were used
             in Amendment 1 for every other policy)
  sensitivity  label/review price 0, 0.05, 0.2 (exploratory)

Reads results/amendment2/<part>/runs.csv (merged by scripts/merge_runs.py) and writes
results/amendment2/analysis.json. Needs numpy and pandas only.

  python -m shiftguard.amendment2
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import load_params, path
from .stats import holm, paired

SUITE = [
    "stable",
    "lighting",
    "prevalence",
    "blur",
    "contaminated",
    "failed_update",
    "heavy_blur",
    "camera_shift",
    "jpeg",
    "lens_dirt",
]
METRICS = [
    "operational_cost",
    "decision_errors",
    "harmful_updates",
    "unnecessary_retrains",
    "verified_labels",
    "reviewed_items",
    "investigations",
    "patience_skips",
    "promotions",
]

# declared comparisons: (metric, a, b); a negative mean difference favours `a`
PRIMARY = ("operational_cost", "sg_patience", "shiftguard")
DINOV2_FAMILY = [
    ("operational_cost", "sg_patience", "static"),
    ("operational_cost", "sg_patience", "unc_review"),
    ("operational_cost", "sg_patience", "sg_budget"),
    ("harmful_updates", "sg_patience", "drift_only"),
    ("harmful_updates", "sg_patience", "shiftguard"),
    ("decision_errors", "sg_patience", "static"),
]
REPLICATION = ("harmful_updates", "shiftguard", "drift_only")
CLIP_FAMILY = [
    ("harmful_updates", "shiftguard", "drift_only"),
    ("operational_cost", "shiftguard", "static"),
    ("operational_cost", "sg_patience", "shiftguard"),
    ("operational_cost", "sg_patience", "static"),
]
EXPLORATORY_EXTERNAL = [
    ("operational_cost", "sg_patience", "shiftguard"),
    ("operational_cost", "sg_patience", "static"),
    ("harmful_updates", "sg_patience", "drift_only"),
]
ABLATIONS = [
    "sg_no_gate",
    "sg_no_rollback",
    "sg_naive_trigger",
    "sg_no_investigate",
    "sg_no_abstain",
    "sg_no_label_check",
    "sg_no_artifact_check",
    "sg_no_prevalence_rule",
]
# declared reading of the safety comparison (harmful updates, sg_patience - shiftguard): safety
# is "kept" only if the upper end of the 95% bootstrap interval is below this margin per seed
SAFETY_MARGIN = 0.5


def operational_cost(row, costs: dict, label_price: float | None = None) -> float:
    lp = costs["verified_label"] if label_price is None else label_price
    return float(
        costs["decision_error"] * row["decision_errors"]
        + costs["harmful_update"] * row["harmful_updates"]
        + costs["unnecessary_retrain"] * row["unnecessary_retrains"]
        + lp * row["verified_labels"]
        + lp * row["reviewed_items"]
    )


def totals(runs: pd.DataFrame, scenarios: list[str]) -> pd.DataFrame:
    r = runs[runs.scenario.isin(scenarios)]
    cols = [m for m in METRICS if m in r]
    return r.groupby(["seed", "policy"])[cols].sum().reset_index()


def compare(tot: pd.DataFrame, metric: str, a: str, b: str) -> dict:
    x = tot.pivot_table(index="seed", columns="policy", values=metric)
    d = (x[a] - x[b]).dropna().to_numpy()
    return {"metric": metric, "a": a, "b": b, **paired(d)}


def verdict(p: float, mean: float) -> str:
    if p >= 0.05:
        return "inconclusive"
    return "first better" if mean < 0 else "first worse"


def family(tot: pd.DataFrame, comps: list[tuple]) -> list[dict]:
    rows = [compare(tot, *c) for c in comps]
    for r, pa in zip(rows, holm([r["p_value"] for r in rows]), strict=True):
        r["p_holm"] = pa
        r["verdict"] = verdict(pa, r["mean_diff"])
    return rows


def single(tot: pd.DataFrame, comp: tuple) -> dict:
    r = compare(tot, *comp)
    r["verdict"] = verdict(r["p_value"], r["mean_diff"])
    return r


def sensitivity(runs: pd.DataFrame, costs: dict) -> list[dict]:
    r = runs[runs.scenario.isin(SUITE)]
    out = []
    for price in costs["sensitivity"]:
        c = r.apply(lambda row, pr=price: operational_cost(row, costs, pr), axis=1)
        x = r.assign(cost=c).groupby(["seed", "policy"])["cost"].sum().unstack()
        for a, b in [("sg_patience", "shiftguard"), ("sg_patience", "static")]:
            out.append({"price": price, "a": a, "b": b, **paired((x[a] - x[b]).to_numpy())})
    return out


def per_scenario(runs: pd.DataFrame) -> dict:
    pols = ["static", "unc_review", "drift_only", "shiftguard", "sg_budget", "sg_patience"]
    r = runs[runs.policy.isin(pols)]
    m = r.groupby(["scenario", "policy"])[["operational_cost", "verified_labels", "harmful_updates"]].mean()
    return {f"{sc}|{pol}": {k: round(float(v), 3) for k, v in row.items()} for (sc, pol), row in m.iterrows()}


def ablations(tot: pd.DataFrame) -> list[dict]:
    """Exploratory: each ablation minus the full controller, per seed (unadjusted p)."""
    out = []
    pols = set(tot.policy)
    for abl in [a for a in ABLATIONS if a in pols]:
        for m in ("operational_cost", "harmful_updates", "decision_errors", "verified_labels"):
            out.append(compare(tot, m, abl, "shiftguard"))
    return out


def load(part: str, seeds: list[int]) -> pd.DataFrame | None:
    f = path("results", "amendment2", part, "runs.csv")
    if not f.exists():
        return None
    r = pd.read_csv(f)
    return r[r.seed.isin(seeds)]


def main() -> None:
    p = load_params()
    a2, costs = p["amendment2"], p["costs"]
    res: dict = {"declared_in": "docs/AMENDMENT_2.md", "safety_margin": SAFETY_MARGIN}
    for backbone in a2["backbones"]:
        runs = load(backbone, a2["seeds"])
        if runs is None or runs.empty:
            continue
        tot = totals(runs, SUITE)
        block = {
            "seeds": sorted(runs.seed.unique().tolist()),
            "n_seeds": int(runs.seed.nunique()),
            "totals_mean": tot.groupby("policy").mean(numeric_only=True).drop(columns="seed").round(3).to_dict(),
            "per_scenario": per_scenario(runs),
            "sensitivity": sensitivity(runs, costs),
            "ablations_exploratory": ablations(tot),
        }
        if backbone == "dinov2_vits14":
            block["primary"] = single(tot, PRIMARY)
            block["family"] = family(tot, DINOV2_FAMILY)
            block["replication"] = single(tot, REPLICATION)
            safety = next(r for r in block["family"] if r["metric"] == "harmful_updates" and r["b"] == "shiftguard")
            block["safety_kept"] = bool(safety["ci95_high"] < SAFETY_MARGIN)
        else:
            block["family"] = family(tot, CLIP_FAMILY)
        res[backbone] = block
    ext = load("external", a2["external_seeds"])
    if ext is not None and not ext.empty:
        scen = sorted(ext.scenario.unique().tolist())
        et = totals(ext, scen)
        res["external_exploratory"] = {
            "seeds": sorted(ext.seed.unique().tolist()),
            "scenarios": scen,
            "comparisons": [compare(et, *c) for c in EXPLORATORY_EXTERNAL],
            "totals_mean": et.groupby("policy").mean(numeric_only=True).drop(columns="seed").round(3).to_dict(),
        }
    out = path("results", "amendment2", "analysis.json")
    out.write_text(json.dumps(res, indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)))
    short = {k: v for k, v in res.items() if not isinstance(v, dict)}
    for k, v in res.items():
        if isinstance(v, dict):
            short[k] = {kk: vv for kk, vv in v.items() if kk in ("primary", "family", "replication", "safety_kept")}
    print(json.dumps(short, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
