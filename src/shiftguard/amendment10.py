"""Amendment 10 (docs/AMENDMENT_10.md): does retraining pay over a LONGER deployment once it is
triggered only by cost evidence, and what does the review rule cost when it buys no labels?
Fresh seeds 1400-1409, the same eight parts, scenarios and frozen drift check as Amendments 8-9,
with a stream three times as long (72 batches, change at batch 8).

  python -m shiftguard.amendment10 run --part visa_dinov2 --seed 1400   # one job (CI)
  python -m shiftguard.amendment10                                       # analysis

`run` writes results/a10_<part>_<seed>/runs.csv. The analysis reads results/amendment10/<part>/runs.csv
(scripts/merge_amendment10.py) and writes results/amendment10/analysis.json with the declared
families J and K (Holm within each family), the declared label accounting, and
docs/RESULTS_AMENDMENT_10.md.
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

POLICIES = ["static", "static_chow", "static_free", "sg_learn", "sg_cost"]


def _params(part: str) -> dict:
    q = params_for(part)
    p = load_params()
    q["amendment9"] = p["amendment9"]
    q["amendment10"] = p["amendment10"]
    q["stream"]["n_batches"] = p["amendment10"]["n_batches"]
    return q


def _one(p: dict, part: str, seed: int, scenario: str) -> list:
    backbone, ext = PARTS[part]
    return S.run_seed(p, backbone, seed, scenarios=[scenario], policies=POLICIES, external=ext or False)[0]


def run(part: str, seed: int, n_jobs: int = 4) -> None:
    p = _params(part)
    every, _ = scenarios(part)
    out = Parallel(n_jobs=n_jobs)(delayed(_one)(p, part, seed, sc) for sc in every)
    df = pd.DataFrame([r for o in out for r in o])
    d = path("results", f"a10_{part}_{seed}", "x").parent
    df.to_csv(d / "runs.csv", index=False)
    print(df.groupby("policy").operational_cost.mean().round(2).to_string())


# ------------------------------------------------------------------ declared tests (section 5)
FAMILY_J = [("operational_cost", "sg_cost", "static_chow")]  # every scenario; two-sided
FAMILY_K = [  # two-sided
    ("operational_cost", "sg_cost", "static_chow", "strong"),  # strong held-out shifts, transform worlds
    ("unnecessary_retrains", "sg_cost", "sg_learn", "all"),  # what the stricter trigger is for
]
EXPLORATORY = [
    ("operational_cost", "sg_learn", "static_chow"),
    ("operational_cost", "sg_cost", "static_free"),
    ("operational_cost", "sg_cost", "static"),
    ("decision_errors", "sg_cost", "static_chow"),
    ("harmful_updates", "sg_cost", "sg_learn"),
]


def _family(rows: list[dict]) -> list[dict]:
    for r, pa in zip(rows, holm([r["p_value"] for r in rows]), strict=True):
        r["p_holm"] = pa
        r["verdict"] = verdict(pa, r["mean_diff"])
    return rows


def load(part: str, seeds: list[int]) -> pd.DataFrame | None:
    f = path("results", "amendment10", part, "runs.csv")
    if not f.exists():
        return None
    r = pd.read_csv(f)
    return r[r.seed.isin(seeds)]


def main() -> None:
    p = load_params()
    a10 = p["amendment10"]
    seeds, costs, strong = a10["seeds"], p["costs"], a10["strong_shifts"]
    res: dict = {"declared_in": "docs/AMENDMENT_10.md", "seeds": seeds, "n_batches": a10["n_batches"], "parts": {}}
    fam_j, fam_k = [], []
    for part in PARTS:
        runs = load(part, seeds)
        if runs is None:
            continue
        every, _ = scenarios(part)
        tot = totals(runs, every)
        fam_j += [{"part": part, "scenarios": "all", **compare(tot, *c)} for c in FAMILY_J]
        for metric, a, b, which in FAMILY_K:
            if which == "strong":
                if PARTS[part][1]:  # external worlds have no strong held-out transform shifts
                    continue
                fam_k.append({"part": part, "scenarios": "strong", **compare(totals(runs, strong), metric, a, b)})
            else:
                fam_k.append({"part": part, "scenarios": "all", **compare(tot, metric, a, b)})
        m = tot.groupby("policy").mean(numeric_only=True)
        n_sc = len(every)
        cpr = m.operational_cost / n_sc
        res["parts"][part] = {
            "n_seeds": int(runs.seed.nunique()),
            "totals_mean": m.drop(columns="seed").round(3).to_dict(),
            "cost_per_run": cpr.round(3).to_dict(),
            "saving_share_sg_cost_vs_static_chow": round(float(1 - cpr["sg_cost"] / cpr["static_chow"]), 4),
            "saving_share_static_free_vs_static_chow": round(float(1 - cpr["static_free"] / cpr["static_chow"]), 4),
            "saving_share_static_free_vs_static": round(float(1 - cpr["static_free"] / cpr["static"]), 4),
            "label_cost_per_run_static_chow": round(
                float(costs["verified_label"] * m.verified_labels["static_chow"] / n_sc), 3
            ),
            # post hoc (added after the results, after the Amendment 11 design attempt; not declared):
            # the price of one verified label at which sg_cost would cost the same as static_free
            "post_hoc_break_even_label_price": round(
                float(
                    (cpr["static_free"] - cpr["sg_cost"]) / (m.verified_labels["sg_cost"] / n_sc)
                    + costs["verified_label"]
                ),
                4,
            ),
            "per_scenario_cost": runs.pivot_table(index="scenario", columns="policy", values="operational_cost")
            .round(2)
            .to_dict(),
            "exploratory": [compare(tot, *c) for c in EXPLORATORY],
        }
    if fam_j:
        res["family_J"] = _family(fam_j)
        res["family_K"] = _family(fam_k)
    res["complete"] = set(res["parts"]) == set(PARTS)
    out = path("results", "amendment10", "analysis.json")
    out.write_text(json.dumps(res, indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)))
    if res["parts"]:
        path("docs", "RESULTS_AMENDMENT_10.md").write_text(report(res))
    short = {
        k: [
            {x: r[x] for x in ("part", "scenarios", "metric", "a", "b", "mean_diff", "p_holm", "verdict")}
            for r in res[k]
        ]
        for k in ("family_J", "family_K")
        if k in res
    }
    print(json.dumps(short, indent=1, default=str))


def report(res: dict) -> str:
    """docs/RESULTS_AMENDMENT_10.md, generated from analysis.json (numbers copied, not typed)."""
    L = [
        "# Amendment 10 results (generated by `python -m shiftguard.amendment10`)",
        "",
        f"Declared in docs/AMENDMENT_10.md before any run on seeds 1400-1409. Streams of {res['n_batches']} batches.",
        "Cost per run is the mean over seeds of a policy's total cost divided by the number of scenarios.",
        "",
        "| Part | static | static_chow | static_free | sg_learn | sg_cost | sg_cost vs static_chow |"
        " static_free vs static_chow | labels per run (static_chow) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for part, b in res["parts"].items():
        c = b["cost_per_run"]
        cells = " | ".join(f"{c[x]:.1f}" for x in ("static", "static_chow", "static_free", "sg_learn", "sg_cost"))
        L.append(
            f"| {NAMES[part]} | {cells} | {-100 * b['saving_share_sg_cost_vs_static_chow']:+.1f}% | "
            f"{-100 * b['saving_share_static_free_vs_static_chow']:+.1f}% | {b['label_cost_per_run_static_chow']:.1f} |"
        )
    for fam, title in (
        ("family_J", "Family J: cost, sg_cost - static_chow, every scenario, long deployment, two-sided"),
        ("family_K", "Family K: strong shifts, and unneeded retrains against sg_learn"),
    ):
        L += [
            "",
            f"## {title}",
            "",
            "| Part | Scenarios | Metric | Mean diff | 95% CI | p (Holm) | seeds lower | verdict |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in res.get(fam, []):
            L.append(
                f"| {NAMES[r['part']]} | {r['scenarios']} | {r['metric']}: {r['a']} - {r['b']} | {r['mean_diff']:+.2f} | "
                f"[{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}] | {r['p_holm']:.3f} | "
                f"{r['seeds_first_lower']}/{r['n_seeds']} | {r['verdict']} |"
            )
    L += [
        "",
        "## Post hoc: break-even price of a verified label (sg_cost would cost the same as static_free)",
        "",
        "Added after the results and after the Amendment 11 design attempt (docs/AMENDMENT_11_DESIGN.md); not declared.",
        "The declared price of a label is 0.1. A negative value means retraining never pays for its labels there.",
        "",
    ]
    L += [f"- {NAMES[part]}: {b['post_hoc_break_even_label_price']:.3f}" for part, b in res["parts"].items()]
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
