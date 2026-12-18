"""Amendment 9 (docs/AMENDMENT_9.md): can retraining save cost BEYOND the cost-aware review rule?
Policies that learn from the reviews the rule asks for, on fresh seeds 1300-1309, the same eight
parts, scenarios and frozen drift check as Amendment 8.

  python -m shiftguard.amendment9 run --part visa_dinov2 --seed 1300   # one job (CI)
  python -m shiftguard.amendment9                                       # analysis

`run` writes results/a9_<part>_<seed>/runs.csv. The analysis reads results/amendment9/<part>/runs.csv
(scripts/merge_amendment9.py) and writes results/amendment9/analysis.json with the declared families
H and I (Holm within each family), the declared descriptive ceiling and the declared secondary
analysis (retrain price 0), and docs/RESULTS_AMENDMENT_9.md.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import simulate as S
from .amendment2 import compare, totals, verdict
from .amendment8 import NAMES, PARTS, params_for, scenarios
from .config import load_params, path
from .stats import holm

POLICIES = ["static", "static_chow", "sg_chow", "sg_learn", "drift_gate_learn", "periodic_learn"]
LEARNERS = ["sg_learn", "drift_gate_learn", "periodic_learn"]


def _params(part: str) -> dict:
    q = params_for(part)
    q["amendment9"] = load_params()["amendment9"]
    return q


def _one(p: dict, part: str, seed: int, scenario: str) -> list:
    backbone, ext = PARTS[part]
    return S.run_seed(p, backbone, seed, scenarios=[scenario], policies=POLICIES, external=ext or False)[0]


def run(part: str, seed: int, n_jobs: int = 4) -> None:
    p = _params(part)
    every, _ = scenarios(part)
    out = Parallel(n_jobs=n_jobs)(delayed(_one)(p, part, seed, sc) for sc in every)
    df = pd.DataFrame([r for o in out for r in o])
    d = path("results", f"a9_{part}_{seed}", "x").parent
    df.to_csv(d / "runs.csv", index=False)
    print(df.groupby("policy").operational_cost.mean().round(2).to_string())


# ------------------------------------------------------------------ declared tests (section 5)
FAMILY_H = [("operational_cost", "sg_learn", "static_chow")]  # every scenario; two-sided
FAMILY_I = [  # two-sided
    ("operational_cost", "sg_learn", "static_chow", "strong"),  # strong held-out shifts, transform worlds
    ("operational_cost", "sg_learn", "periodic_learn", "all"),
    ("harmful_updates", "sg_learn", "drift_gate_learn", "all"),
]
EXPLORATORY = [
    ("operational_cost", "sg_learn", "sg_chow"),
    ("operational_cost", "sg_learn", "static"),
    ("operational_cost", "drift_gate_learn", "static_chow"),
    ("operational_cost", "periodic_learn", "static_chow"),
    ("decision_errors", "sg_learn", "static_chow"),
    ("reviewed_items", "sg_learn", "static_chow"),
]


def _family(rows: list[dict]) -> list[dict]:
    for r, pa in zip(rows, holm([r["p_value"] for r in rows]), strict=True):
        r["p_holm"] = pa
        r["verdict"] = verdict(pa, r["mean_diff"])
    return rows


def load(part: str, seeds: list[int], sub: str = "") -> pd.DataFrame | None:
    f = path("results", "amendment9", *([sub] if sub else []), part, "runs.csv")
    if not f.exists():
        return None
    r = pd.read_csv(f)
    return r[r.seed.isin(seeds)]


def ceiling(runs: pd.DataFrame, policy: str = "static_chow") -> dict:
    """Declared descriptive analysis: the extra cost a change causes under the review rule alone
    (cost of `policy` on a changed scenario minus its cost on the unchanged scenario of the same
    seed), per scenario, mean over seeds. No retraining policy that is no better than the original
    model on unchanged images can win back more than this."""
    sc = runs[runs.policy == policy].pivot_table(index="seed", columns="scenario", values="operational_cost")
    base = "ext_stable" if "ext_stable" in sc else "stable"
    ex = sc.sub(sc[base], axis=0).drop(columns=[base]).mean()
    return {
        "unchanged_scenario": base,
        "excess_cost_per_run": ex.round(2).to_dict(),
        "share_of_changed_scenarios_above_retrain_price": round(float((ex > 10).mean()), 4),
    }


def main() -> None:
    p = load_params()
    seeds, costs = p["amendment9"]["seeds"], p["costs"]
    strong = p["amendment9"]["strong_shifts"]
    res: dict = {"declared_in": "docs/AMENDMENT_9.md", "seeds": seeds, "parts": {}}
    fam_h, fam_i = [], []
    for part in PARTS:
        runs = load(part, seeds)
        if runs is None:
            continue
        every, _ = scenarios(part)
        tot = totals(runs, every)
        fam_h += [{"part": part, "scenarios": "all", **compare(tot, *c)} for c in FAMILY_H]
        for metric, a, b, which in FAMILY_I:
            if which == "strong":
                if PARTS[part][1]:  # external worlds have no strong held-out transform shifts
                    continue
                fam_i.append({"part": part, "scenarios": "strong", **compare(totals(runs, strong), metric, a, b)})
            else:
                fam_i.append({"part": part, "scenarios": "all", **compare(tot, metric, a, b)})
        m = tot.groupby("policy").mean(numeric_only=True)
        # declared secondary analysis: the same runs with an unneeded retrain priced at 0
        free = runs.copy()
        free["operational_cost"] = [
            S.operational_cost(r, {**costs, "unnecessary_retrain": 0}) for r in free.to_dict("records")
        ]
        tot0 = totals(free, every)
        m0 = tot0.groupby("policy").mean(numeric_only=True)
        n_sc = len(every)
        res["parts"][part] = {
            "n_seeds": int(runs.seed.nunique()),
            "totals_mean": m.drop(columns="seed").round(3).to_dict(),
            "cost_per_run": (m.operational_cost / n_sc).round(3).to_dict(),
            "saving_share_sg_learn_vs_static_chow": round(
                float(1 - m.operational_cost["sg_learn"] / m.operational_cost["static_chow"]), 4
            ),
            "saving_share_sg_learn_vs_static": round(
                float(1 - m.operational_cost["sg_learn"] / m.operational_cost["static"]), 4
            ),
            "rule_without_labels_cost_per_run": round(
                float(
                    (m.operational_cost["static_chow"] - costs["verified_label"] * m.verified_labels["static_chow"])
                    / n_sc
                ),
                3,
            ),
            "ceiling": ceiling(runs),
            "retrain_price_zero": {
                "cost_per_run": (m0.operational_cost / n_sc).round(3).to_dict(),
                "sg_learn_vs_static_chow": compare(tot0, "operational_cost", "sg_learn", "static_chow"),
                "periodic_learn_vs_static_chow": compare(tot0, "operational_cost", "periodic_learn", "static_chow"),
            },
            "per_scenario_cost": runs.pivot_table(index="scenario", columns="policy", values="operational_cost")
            .round(2)
            .to_dict(),
            "exploratory": [compare(tot, *c) for c in EXPLORATORY],
        }
    if fam_h:
        res["family_H"] = _family(fam_h)
        res["family_I"] = _family(fam_i)
    res["complete"] = set(res["parts"]) == set(PARTS)
    out = path("results", "amendment9", "analysis.json")
    out.write_text(json.dumps(res, indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)))
    if res["parts"]:
        path("docs", "RESULTS_AMENDMENT_9.md").write_text(report(res))
    short = {
        k: [
            {x: r[x] for x in ("part", "scenarios", "metric", "a", "b", "mean_diff", "p_holm", "verdict")}
            for r in res[k]
        ]
        for k in ("family_H", "family_I")
        if k in res
    }
    print(json.dumps(short, indent=1, default=str))


def report(res: dict) -> str:
    """docs/RESULTS_AMENDMENT_9.md, generated from analysis.json (numbers copied, not typed)."""
    L = [
        "# Amendment 9 results (generated by `python -m shiftguard.amendment9`)",
        "",
        "Declared in docs/AMENDMENT_9.md before any run on seeds 1300-1309. Cost per run is the mean over",
        "seeds of a policy's total cost divided by the number of scenarios of the part.",
        "",
        "| Part | static | static_chow | rule, no labels bought | sg_chow | sg_learn | drift_gate_learn | periodic_learn |"
        " sg_learn vs static_chow | changed scenarios whose extra cost under the rule exceeds one retrain (10) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for part, b in res["parts"].items():
        c = b["cost_per_run"]
        cells = " | ".join(f"{c[x]:.1f}" for x in ("static", "static_chow"))
        cells2 = " | ".join(f"{c[x]:.1f}" for x in ("sg_chow", "sg_learn", "drift_gate_learn", "periodic_learn"))
        L.append(
            f"| {NAMES[part]} | {cells} | {b['rule_without_labels_cost_per_run']:.1f} | {cells2} | "
            f"{-100 * b['saving_share_sg_learn_vs_static_chow']:+.1f}% | "
            f"{100 * b['ceiling']['share_of_changed_scenarios_above_retrain_price']:.0f}% |"
        )
    for fam, title in (
        ("family_H", "Family H: cost, sg_learn - static_chow (retraining beyond the rule), every scenario, two-sided"),
        ("family_I", "Family I: strong shifts, the periodic baseline, and safety"),
    ):
        L += [
            "",
            f"## {title}",
            "",
            "| Part | Scenarios | Metric | Mean diff | 95% CI | p (Holm) | seeds lower | verdict |",
        ]
        L.append("|---|---|---|---|---|---|---|---|")
        for r in res.get(fam, []):
            L.append(
                f"| {NAMES[r['part']]} | {r['scenarios']} | {r['metric']}: {r['a']} - {r['b']} | {r['mean_diff']:+.2f} | "
                f"[{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}] | {r['p_holm']:.3f} | "
                f"{r['seeds_first_lower']}/{r['n_seeds']} | {r['verdict']} |"
            )
    L += ["", "## Declared secondary analysis: an unneeded retrain priced at 0 (same runs, cost recomputed)", ""]
    L += [
        "| Part | static_chow | sg_learn | periodic_learn | sg_learn - static_chow | p (uncorrected) |",
        "|---|---|---|---|---|---|",
    ]
    for part, b in res["parts"].items():
        z = b["retrain_price_zero"]
        c = z["cost_per_run"]
        r = z["sg_learn_vs_static_chow"]
        L.append(
            f"| {NAMES[part]} | {c['static_chow']:.1f} | {c['sg_learn']:.1f} | {c['periodic_learn']:.1f} | "
            f"{r['mean_diff']:+.2f} | {r['p_value']:.3f} |"
        )
    L += ["", "## Declared descriptive ceiling: extra cost per run a change causes under the rule alone", ""]
    for part, b in res["parts"].items():
        ex = b["ceiling"]["excess_cost_per_run"]
        L.append(f"- {NAMES[part]}: " + ", ".join(f"{k} {v:+.1f}" for k, v in ex.items()))
    L += ["", "## Exploratory (no correction)", ""]
    L += ["| Part | Metric | Mean diff | 95% CI | p | seeds lower |", "|---|---|---|---|---|---|"]
    for part, b in res["parts"].items():
        for r in b["exploratory"]:
            L.append(
                f"| {NAMES[part]} | {r['metric']}: {r['a']} - {r['b']} | {r['mean_diff']:+.2f} | "
                f"[{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}] | {r['p_value']:.3f} | "
                f"{r['seeds_first_lower']}/{r['n_seeds']} |"
            )
    return "\n".join(L) + "\n"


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
