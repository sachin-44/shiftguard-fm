"""Amendment 8 (docs/AMENDMENT_8.md): cost-aware review and changes that come slowly or touch
only part of the line, on fresh seeds 1200-1209, three backbones and five image sources.

  python -m shiftguard.amendment8 run --part visa_dinov2 --seed 1200   # one job (CI)
  python -m shiftguard.amendment8                                       # analysis

`run` writes results/a8_<part>_<seed>/: runs.csv (per run, the usual columns) and trigger.json
(how often the frozen combined drift trigger fired for the never-update policy). The analysis
reads results/amendment8/<part>/runs.csv and trigger.json (scripts/merge_amendment8.py) and writes
results/amendment8/analysis.json with the declared families E, F and G (Holm within each family)
and everything else marked exploratory.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import simulate as S
from .amendment2 import compare, totals, verdict
from .config import load_params, path
from .stats import holm

# part -> (backbone, external world or None)
PARTS = {
    "visa_dinov2": ("dinov2_vits14", None),
    "visa_clip": ("clip_vitb16", None),
    "visa_siglip": ("siglip_vitb16", None),
    "ksdd2": ("dinov2_vits14", None),
    "mvtec2": ("dinov2_vits14", "mvtec2"),
    "realiad": ("dinov2_vits14", "realiad"),
    "m2ad_view": ("dinov2_vits14", "m2ad_view"),
    "m2ad_light": ("dinov2_vits14", "m2ad_light"),
}
# the original policies and the same policies with the cost-aware review rule (Chow's rule)
POLICIES = [
    "static",
    "unc_review",
    "drift_only",
    "drift_gate",
    "ddm_gate",
    "shiftguard",
    "sg_review",
    "static_chow",
    "unc_review_chow",
    "drift_only_chow",
    "drift_gate_chow",
    "ddm_gate_chow",
    "sg_chow",
]


def scenarios(part: str) -> tuple[list[str], list[str]]:
    """(every scenario of the part, the new slow and partial ones)."""
    if PARTS[part][1]:
        return S.EXTERNAL_SCENARIOS + S.A8_EXTERNAL_SCENARIOS, list(S.A8_EXTERNAL_SCENARIOS)
    return S.SCENARIOS + S.A8_SCENARIOS, list(S.A8_SCENARIOS)


def params_for(part: str) -> dict:
    p = load_params()
    backbone = PARTS[part][0]
    sel_file = p["amendment3"]["selected"].get(backbone)
    sel = json.loads(path(sel_file).read_text()) if sel_file else None
    q = S.frozen_params(p, sel)
    q["controller"]["drift_detector"] = p["amendment8"]["detector"]
    return q


def _one(p: dict, part: str, seed: int, scenario: str) -> tuple[list, dict]:
    backbone, ext = PARTS[part]
    return S.run_seed(p, backbone, seed, scenarios=[scenario], policies=POLICIES, external=ext or False)


def trigger_summary(traces: dict, part: str) -> dict:
    """Share of drift checks the combined trigger flagged for `static`: before the change (all
    scenarios), and after it on the new slow (gradual) and partial scenarios separately."""
    change = load_params()["stream"]["change_at"]
    c: dict[str, list] = {"pre": [], "post_gradual": [], "post_partial": [], "post_other_shift": []}
    unshifted = {"stable", "prevalence", "ext_stable"}
    for key, log in traces.items():
        _, sc, pol = key.split("|")
        if pol != "static":
            continue
        for b in log:
            if b["t"] < change:
                c["pre"].append(bool(b["input_drift"]))
            elif "gradual" in sc:
                c["post_gradual"].append(bool(b["input_drift"]))
            elif "partial" in sc:
                c["post_partial"].append(bool(b["input_drift"]))
            elif sc not in unshifted:
                c["post_other_shift"].append(bool(b["input_drift"]))
    return {f"{k}_flagged_share": (round(float(np.mean(v)), 4) if v else None) for k, v in c.items()}


def run(part: str, seed: int, n_jobs: int = 4) -> None:
    p = params_for(part)
    every, _ = scenarios(part)
    out = Parallel(n_jobs=n_jobs)(delayed(_one)(p, part, seed, sc) for sc in every)
    rows = [r for o in out for r in o[0]]
    traces = {k: v for o in out for k, v in o[1].items()}
    df = pd.DataFrame(rows)
    d = path("results", f"a8_{part}_{seed}", "x").parent
    df.to_csv(d / "runs.csv", index=False)
    (d / "trigger.json").write_text(json.dumps(trigger_summary(traces, part), indent=1))
    print(df.groupby("policy").operational_cost.mean().round(2).to_string())


# ------------------------------------------------------------------ declared tests (section 5)
FAMILY_E = [("operational_cost", "sg_chow", "static")]  # every scenario of the part
FAMILY_F = [("operational_cost", "sg_chow", "static"), ("harmful_updates", "sg_chow", "drift_only_chow")]  # new only
FAMILY_G = [("operational_cost", "sg_chow", "static_chow")]  # every scenario; two-sided, no direction claimed
EXPLORATORY = [
    ("operational_cost", "sg_chow", "sg_review"),
    ("operational_cost", "static_chow", "static"),
    ("operational_cost", "sg_chow", "unc_review_chow"),
    ("operational_cost", "sg_chow", "drift_gate_chow"),
    ("operational_cost", "sg_chow", "ddm_gate_chow"),
    ("operational_cost", "sg_review", "static"),
    ("harmful_updates", "sg_chow", "drift_only"),
    ("harmful_updates", "drift_gate_chow", "drift_only_chow"),
    ("decision_errors", "sg_chow", "static"),
]


def _family(rows: list[dict]) -> list[dict]:
    for r, pa in zip(rows, holm([r["p_value"] for r in rows]), strict=True):
        r["p_holm"] = pa
        r["verdict"] = verdict(pa, r["mean_diff"])
    return rows


def load(part: str, seeds: list[int]) -> pd.DataFrame | None:
    f = path("results", "amendment8", part, "runs.csv")
    if not f.exists():
        return None
    r = pd.read_csv(f)
    return r[r.seed.isin(seeds)]


def main() -> None:
    p = load_params()
    seeds = p["amendment8"]["seeds"]
    res: dict = {"declared_in": "docs/AMENDMENT_8.md", "seeds": seeds, "parts": {}}
    fam_e, fam_f, fam_g = [], [], []
    for part in PARTS:
        runs = load(part, seeds)
        if runs is None:
            continue
        every, new = scenarios(part)
        tot, tot_new = totals(runs, every), totals(runs, new)
        fam_e += [{"part": part, "scenarios": "all", **compare(tot, *c)} for c in FAMILY_E]
        fam_f += [{"part": part, "scenarios": "slow_and_partial", **compare(tot_new, *c)} for c in FAMILY_F]
        fam_g += [{"part": part, "scenarios": "all", **compare(tot, *c)} for c in FAMILY_G]
        m = tot.groupby("policy").mean(numeric_only=True)
        mn = tot_new.groupby("policy").mean(numeric_only=True)
        trig = json.loads(path("results", "amendment8", part, "trigger.json").read_text())
        res["parts"][part] = {
            "n_seeds": int(runs.seed.nunique()),
            "totals_mean": m.drop(columns="seed").round(3).to_dict(),
            "totals_mean_slow_and_partial": mn.drop(columns="seed").round(3).to_dict(),
            "saving_share_sg_chow_vs_static": round(
                float(1 - m.operational_cost["sg_chow"] / m.operational_cost["static"]), 4
            ),
            "saving_share_sg_review_vs_static": round(
                float(1 - m.operational_cost["sg_review"] / m.operational_cost["static"]), 4
            ),
            "saving_share_sg_chow_vs_static_slow_and_partial": round(
                float(1 - mn.operational_cost["sg_chow"] / mn.operational_cost["static"]), 4
            ),
            "per_scenario_cost": runs.pivot_table(index="scenario", columns="policy", values="operational_cost")
            .round(2)
            .to_dict(),
            "per_scenario_harm": runs.pivot_table(index="scenario", columns="policy", values="harmful_updates")
            .round(3)
            .to_dict(),
            "trigger": trig,
            "exploratory": [compare(tot, *c) for c in EXPLORATORY],
        }
    if fam_e:
        res["family_E"] = _family(fam_e)
        res["family_F"] = _family(fam_f)
        res["family_G"] = _family(fam_g)
    res["complete"] = set(res["parts"]) == set(PARTS)
    out = path("results", "amendment8", "analysis.json")
    out.write_text(json.dumps(res, indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)))
    short = {
        k: [{x: r[x] for x in ("part", "metric", "a", "b", "mean_diff", "p_holm", "verdict")} for r in res[k]]
        for k in ("family_E", "family_F", "family_G")
        if k in res
    }
    print(json.dumps(short, indent=1, default=str))


def cli() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    r = sub.add_parser("run")
    r.add_argument("--part", required=True, choices=list(PARTS))
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--n-jobs", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.part, a.seed, a.n_jobs)
    else:
        main()


if __name__ == "__main__":
    cli()
