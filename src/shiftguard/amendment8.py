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


def _one(p: dict, part: str, seed: int, scenario: str, policies: list | None = None) -> tuple[list, dict]:
    backbone, ext = PARTS[part]
    return S.run_seed(p, backbone, seed, scenarios=[scenario], policies=policies or POLICIES, external=ext or False)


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


def run(part: str, seed: int, n_jobs: int = 4, review_price: float | None = None, policies: list | None = None) -> None:
    """One part and seed. `review_price` (exploratory sensitivity, not declared): price a review
    at this cost instead of the declared 0.1, which also moves the rule's threshold c."""
    p = params_for(part)
    if review_price is not None:
        p["costs"]["reviewed_item"] = review_price
    every, _ = scenarios(part)
    out = Parallel(n_jobs=n_jobs)(delayed(_one)(p, part, seed, sc, policies) for sc in every)
    rows = [r for o in out for r in o[0]]
    traces = {k: v for o in out for k, v in o[1].items()}
    df = pd.DataFrame(rows)
    name = f"a8_{part}_{seed}" if review_price is None else f"a8s_{part}_{seed}"
    d = path("results", name, "x").parent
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
        n_items = len(every) * p["stream"]["n_batches"] * p["stream"]["batch_size"]
        costs = p["costs"]
        # reference (descriptive): a person reviews every item, so no automatic decision is wrong
        review_all = costs["reviewed_item"] * n_items + costs["verified_label"] * m.verified_labels["static"]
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
            "share_reviewed": {
                k: round(float(m.reviewed_items[k] / n_items), 4)
                for k in ("static", "sg_review", "static_chow", "sg_chow")
            },
            "cost_per_run_review_everything": round(float(review_all / len(every)), 3),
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
    sens = {}
    costs = p["costs"]
    for part in PARTS:  # exploratory, added during the runs (docs/AMENDMENT_8.md, note)
        f = path("results", "amendment8", "sensitivity_review_0.3", part, "runs.csv")
        if not f.exists():
            continue
        r = pd.read_csv(f)
        r = r[r.seed.isin(seeds)]
        every, _ = scenarios(part)
        tot = totals(r, every)
        m = tot.groupby("policy").mean(numeric_only=True)
        n_items = len(every) * p["stream"]["n_batches"] * p["stream"]["batch_size"]
        sens[part] = {
            "review_price": 0.3,
            "n_seeds": int(r.seed.nunique()),
            "cost_per_run_review_everything": round(
                float((0.3 * n_items + costs["verified_label"] * m.verified_labels["static"]) / len(every)), 3
            ),
            "cost_per_run": (m.operational_cost / len(every)).round(3).to_dict(),
            "share_reviewed": (m.reviewed_items / n_items).round(4).to_dict(),
            "saving_share_sg_chow_vs_static": round(
                float(1 - m.operational_cost["sg_chow"] / m.operational_cost["static"]), 4
            ),
            "exploratory": [
                compare(tot, "operational_cost", "sg_chow", "static"),
                compare(tot, "operational_cost", "sg_chow", "static_chow"),
                compare(tot, "operational_cost", "sg_chow", "sg_review"),
            ],
        }
    if sens:
        res["sensitivity_review_price"] = sens
    out = path("results", "amendment8", "analysis.json")
    out.write_text(json.dumps(res, indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)))
    if res["parts"]:
        path("docs", "RESULTS_AMENDMENT_8.md").write_text(report(res))
    short = {
        k: [{x: r[x] for x in ("part", "metric", "a", "b", "mean_diff", "p_holm", "verdict")} for r in res[k]]
        for k in ("family_E", "family_F", "family_G")
        if k in res
    }
    print(json.dumps(short, indent=1, default=str))


NAMES = {
    "visa_dinov2": "VisA, DINOv2",
    "visa_clip": "VisA, CLIP",
    "visa_siglip": "VisA, SigLIP",
    "ksdd2": "KSDD2, DINOv2",
    "mvtec2": "MVTec AD 2",
    "realiad": "Real-IAD",
    "m2ad_view": "M2AD camera",
    "m2ad_light": "M2AD lighting",
}


def report(res: dict) -> str:
    """docs/RESULTS_AMENDMENT_8.md, generated from analysis.json (numbers copied, not typed)."""
    L = [
        "# Amendment 8 results (generated by `python -m shiftguard.amendment8`)",
        "",
        "Declared in docs/AMENDMENT_8.md before any run on seeds 1200-1209. Cost per run is the mean",
        "over seeds of a policy's total cost divided by the number of scenarios of the part.",
        "",
        "| Part | static | sg_review | static_chow | sg_chow | saving sg_chow vs static | harmful, slow+partial:"
        " drift_only_chow / drift_gate_chow / sg_chow | flagged after a slow / partial change (pre-change) |"
        " share reviewed, static / sg_chow | cost per run if a person reviewed everything |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for part, b in res["parts"].items():
        m, n_sc = b["totals_mean"]["operational_cost"], len(b["per_scenario_cost"]["static"])
        h = b["totals_mean_slow_and_partial"]["harmful_updates"]
        t = b["trigger"]["mean_over_seeds"]
        c = " | ".join(f"{m[x] / n_sc:.1f}" for x in ("static", "sg_review", "static_chow", "sg_chow"))
        L.append(
            f"| {NAMES[part]} | {c} | {100 * b['saving_share_sg_chow_vs_static']:.1f}% | "
            f"{h['drift_only_chow']:.1f} / {h['drift_gate_chow']:.1f} / {h['sg_chow']:.1f} | "
            f"{100 * t['post_gradual_flagged_share']:.1f}% / {100 * t['post_partial_flagged_share']:.1f}% "
            f"({100 * t['pre_flagged_share']:.1f}%) | {100 * b['share_reviewed']['static']:.1f}% / "
            f"{100 * b['share_reviewed']['sg_chow']:.1f}% | {b['cost_per_run_review_everything']:.1f} |"
        )
    for fam, title in (
        ("family_E", "Family E: cost, sg_chow - static, every scenario"),
        ("family_F", "Family F: slow and partial changes"),
        ("family_G", "Family G: cost, sg_chow - static_chow (the controller beyond the rule), two-sided"),
    ):
        L += ["", f"## {title}", "", "| Part | Metric | Mean diff | 95% CI | p (Holm) | seeds lower | verdict |"]
        L.append("|---|---|---|---|---|---|---|")
        for r in res.get(fam, []):
            L.append(
                f"| {NAMES[r['part']]} | {r['metric']}: {r['a']} - {r['b']} | {r['mean_diff']:+.2f} | "
                f"[{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}] | {r['p_holm']:.3f} | "
                f"{r['seeds_first_lower']}/{r['n_seeds']} | {r['verdict']} |"
            )
    L += ["", "## Exploratory (no correction; labelled exploratory in every document)", ""]
    L += ["| Part | Metric | Mean diff | 95% CI | p | seeds lower |", "|---|---|---|---|---|---|"]
    for part, b in res["parts"].items():
        for r in b["exploratory"]:
            L.append(
                f"| {NAMES[part]} | {r['metric']}: {r['a']} - {r['b']} | {r['mean_diff']:+.2f} | "
                f"[{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}] | {r['p_value']:.3f} | "
                f"{r['seeds_first_lower']}/{r['n_seeds']} |"
            )
    if "sensitivity_review_price" in res:
        L += ["", "## Exploratory sensitivity: a review priced at 0.3 instead of 0.1 (rule threshold c = 0.3)", ""]
        L += ["| Part | static | sg_review | static_chow | sg_chow | saving sg_chow vs static | p (sg_chow - static) |"]
        L.append("|---|---|---|---|---|---|---|")
        for part, b in res["sensitivity_review_price"].items():
            c = b["cost_per_run"]
            L.append(
                f"| {NAMES[part]} | {c['static']:.1f} | {c['sg_review']:.1f} | {c['static_chow']:.1f} | "
                f"{c['sg_chow']:.1f} | {100 * b['saving_share_sg_chow_vs_static']:.1f}% | "
                f"{b['exploratory'][0]['p_value']:.3f} |"
            )
    return "\n".join(L) + "\n"


def cli() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    r = sub.add_parser("run")
    r.add_argument("--part", required=True, choices=list(PARTS))
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--n-jobs", type=int, default=4)
    r.add_argument("--review-price", type=float, default=None, help="exploratory sensitivity only")
    r.add_argument("--policies", nargs="*", default=None)
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.part, a.seed, a.n_jobs, a.review_price, a.policies)
    else:
        main()


if __name__ == "__main__":
    cli()
