"""Amendment 12 (docs/AMENDMENT_12.md): a model of when labels and retraining pay.

The cost difference between two policies is modelled as linear in the number of batches after the
change, per part: D(L) = a + b * (L - change_at). The model is fitted on the tuning seeds at two
deployment lengths and its predictions for a third, longer length are declared before any run on
the fresh seeds, then tested there.

  python -m shiftguard.amendment12 run --part visa_dinov2 --seed 100 --batches 24   # one job (CI)
  python -m shiftguard.amendment12 fit        # fit on the tuning-seed runs, write the predictions
  python -m shiftguard.amendment12            # test the declared predictions on the fresh seeds
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

from . import simulate as S
from .amendment2 import compare, totals, verdict
from .amendment8 import NAMES, PARTS, params_for, scenarios
from .config import load_params, path
from .stats import holm

POLICIES = ["static_chow", "static_free", "sg_cost"]
PAIRS = [("sg_cost", "static_chow"), ("sg_cost", "static_free")]


def _params(part: str, batches: int) -> dict:
    q = params_for(part)
    p = load_params()
    for k in ("amendment9", "amendment10", "amendment12"):
        q[k] = p[k]
    q["stream"]["n_batches"] = int(batches)
    return q


def _one(p: dict, part: str, seed: int, scenario: str) -> list:
    backbone, ext = PARTS[part]
    return S.run_seed(p, backbone, seed, scenarios=[scenario], policies=POLICIES, external=ext or False)[0]


def run(part: str, seed: int, batches: int, n_jobs: int = 4) -> None:
    p = _params(part, batches)
    every, _ = scenarios(part)
    out = Parallel(n_jobs=n_jobs)(delayed(_one)(p, part, seed, sc) for sc in every)
    df = pd.DataFrame([r for o in out for r in o])
    df["batches"] = int(batches)
    d = path("results", f"a12_{part}_{seed}_{batches}", "x").parent
    df.to_csv(d / "runs.csv", index=False)
    print(df.groupby("policy").operational_cost.mean().round(2).to_string())


def per_seed_diff(runs: pd.DataFrame, a: str, b: str, every: list) -> pd.Series:
    """Per-seed cost difference a - b, as cost per run (seed total over the number of scenarios)."""
    t = runs[runs.scenario.isin(every)].pivot_table(
        index="seed", columns="policy", values="operational_cost", aggfunc="sum"
    )
    return (t[a] - t[b]) / len(every)


def fit() -> dict:
    """Fit D(L) = a + b (L - change_at) per part and pair on the tuning seeds; predict the test length
    with a 95% prediction interval for the MEAN over ten fresh seeds."""
    p = load_params()
    a12, change = p["amendment12"], p["stream"]["change_at"]
    L1, L2 = a12["design_lengths"]
    Lt = a12["test_length"]
    res: dict = {"fitted_on": a12["tuning_seeds"], "lengths": [L1, L2], "test_length": Lt, "parts": {}}
    for part in a12["parts"]:
        f = path("results", "amendment12", "design", part, "runs.csv")
        if not f.exists():
            continue
        runs = pd.read_csv(f)
        every, _ = scenarios(part)
        out = {}
        for a, b in PAIRS:
            d1 = per_seed_diff(runs[runs.batches == L1], a, b, every)
            d2 = per_seed_diff(runs[runs.batches == L2], a, b, every)
            slope = (d2 - d1) / (L2 - L1)  # per seed: change per extra batch after the change
            icpt = d1 - slope * (L1 - change)
            pred = icpt + slope * (Lt - change)  # per tuning seed
            n = len(pred)
            # prediction interval for the mean of 10 new seeds: seed spread (tuning) and the new mean's
            se = float(pred.std(ddof=1)) * np.sqrt(1 / n + 1 / 10) if n > 1 else float("nan")
            tq = float(stats.t.ppf(0.975, n - 1)) if n > 1 else float("nan")
            m = float(pred.mean())
            out[f"{a}-{b}"] = {
                "slope_per_batch": round(float(slope.mean()), 4),
                "intercept": round(float(icpt.mean()), 3),
                "predicted_at_test_length": round(m, 3),
                "prediction_interval_95": [round(m - tq * se, 3), round(m + tq * se, 3)],
                "predicted_sign": int(np.sign(m)),
                "break_even_batches": (
                    round(float(change - icpt.mean() / slope.mean()), 1) if slope.mean() != 0 else None
                ),
            }
        res["parts"][part] = out
    path("results", "amendment12", "predictions.json").write_text(json.dumps(res, indent=2))
    return res


FAMILY_L = [("operational_cost", "sg_cost", "static_chow")]  # at the test length; two-sided


def main() -> None:
    p = load_params()
    a12 = p["amendment12"]
    pred = json.loads(path("results", "amendment12", "predictions.json").read_text())
    res: dict = {
        "declared_in": "docs/AMENDMENT_12.md",
        "seeds": a12["seeds"],
        "test_length": a12["test_length"],
        "parts": {},
    }
    fam = []
    for part in a12["parts"]:
        f = path("results", "amendment12", part, "runs.csv")
        if not f.exists():
            continue
        runs = pd.read_csv(f)
        runs = runs[runs.seed.isin(a12["seeds"])]
        every, _ = scenarios(part)
        tot = totals(runs, every)
        fam += [{"part": part, **compare(tot, *c)} for c in FAMILY_L]
        checks = {}
        for a, b in PAIRS:
            obs = per_seed_diff(runs, a, b, every)
            pr = pred["parts"][part][f"{a}-{b}"]
            lo, hi = pr["prediction_interval_95"]
            om = float(obs.mean())
            checks[f"{a}-{b}"] = {
                "observed_mean": round(om, 3),
                "predicted": pr["predicted_at_test_length"],
                "interval": [lo, hi],
                "inside_interval": bool(lo <= om <= hi),
                "sign_matches": bool(np.sign(om) == pr["predicted_sign"]),
            }
        m = tot.groupby("policy").mean(numeric_only=True)
        cpr = m.operational_cost / len(every)
        res["parts"][part] = {
            "n_seeds": int(runs.seed.nunique()),
            "cost_per_run": cpr.round(3).to_dict(),
            "saving_share_sg_cost_vs_static_chow": round(float(1 - cpr["sg_cost"] / cpr["static_chow"]), 4),
            "prediction_checks": checks,
        }
    if fam:
        for r, pa in zip(fam, holm([r["p_value"] for r in fam]), strict=True):
            r["p_holm"] = pa
            r["verdict"] = verdict(pa, r["mean_diff"])
        res["family_L"] = fam
        allc = [c for b in res["parts"].values() for c in b["prediction_checks"].values()]
        res["summary"] = {
            "inside_interval": sum(c["inside_interval"] for c in allc),
            "sign_matches": sum(c["sign_matches"] for c in allc),
            "n_predictions": len(allc),
        }
    res["complete"] = set(res["parts"]) == set(a12["parts"])
    path("results", "amendment12", "analysis.json").write_text(
        json.dumps(res, indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else str(o))
    )
    if res["parts"]:
        path("docs", "RESULTS_AMENDMENT_12.md").write_text(report(res, pred))
    print(json.dumps(res.get("summary"), indent=1), json.dumps([(r["part"], r["mean_diff"], r["p_holm"]) for r in fam]))


def report(res: dict, pred: dict) -> str:
    L = [
        "# Amendment 12 results (generated by `python -m shiftguard.amendment12`)",
        "",
        f"Predictions fitted on tuning seeds {pred['fitted_on']} at {pred['lengths']} batches and declared in",
        f"docs/AMENDMENT_12.md before any run on seeds {res['seeds'][0]}-{res['seeds'][-1]} at {res['test_length']} batches.",
        "Differences are cost per run (seed total over the number of scenarios), mean over seeds.",
        "",
        "| Part | Pair | Predicted | 95% prediction interval | Observed | Inside | Sign matches |",
        "|---|---|---|---|---|---|---|",
    ]
    for part, b in res["parts"].items():
        for k, c in b["prediction_checks"].items():
            L.append(
                f"| {NAMES[part]} | {k} | {c['predicted']:+.2f} | [{c['interval'][0]:+.2f}, {c['interval'][1]:+.2f}] | "
                f"{c['observed_mean']:+.2f} | {'yes' if c['inside_interval'] else 'no'} | {'yes' if c['sign_matches'] else 'no'} |"
            )
    if "summary" in res:
        s = res["summary"]
        L += [
            "",
            f"Inside the interval: {s['inside_interval']} of {s['n_predictions']}; sign matches: {s['sign_matches']} of {s['n_predictions']}.",
        ]
    L += [
        "",
        "## Family L: cost, sg_cost - static_chow, at the test length, two-sided",
        "",
        "| Part | Mean diff (seed total) | 95% CI | p (Holm) | seeds lower | verdict |",
        "|---|---|---|---|---|---|",
    ]
    for r in res.get("family_L", []):
        L.append(
            f"| {NAMES[r['part']]} | {r['mean_diff']:+.2f} | [{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}] | "
            f"{r['p_holm']:.3f} | {r['seeds_first_lower']}/{r['n_seeds']} | {r['verdict']} |"
        )
    return "\n".join(L) + "\n"


def cli() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    r = sub.add_parser("run")
    r.add_argument("--part", required=True, choices=list(PARTS))
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--batches", type=int, required=True)
    r.add_argument("--n-jobs", type=int, default=4)
    sub.add_parser("fit")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.part, a.seed, a.batches, a.n_jobs)
    elif a.cmd == "fit":
        print(json.dumps(fit(), indent=1))
    else:
        main()


if __name__ == "__main__":
    cli()
