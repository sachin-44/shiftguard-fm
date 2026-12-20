"""Amendment 13 (docs/AMENDMENT_13.md): the Amendment 12 model of when retraining and labels pay,
refitted on ten practice seeds (110-119) and tested on fresh seeds (1600-1609) at 216 batches.

Runs use `python -m shiftguard.amendment12 run --part P --seed S --batches L` (the same code and
policies). Results are merged with scripts/merge_amendment13.py into results/amendment13/.

  python -m shiftguard.amendment13 fit     # fit on the practice-seed runs, write the predictions
  python -m shiftguard.amendment13         # test the declared predictions on the fresh seeds

Change from Amendment 12, declared before any run: a prediction interval is never narrower than
one unneeded retrain per seed spread over the part's scenarios (retrain price / number of
scenarios, per run), because a policy can retrain once by chance even where no fitting seed did.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy import stats

from .amendment2 import compare, totals, verdict
from .amendment8 import NAMES, scenarios
from .amendment12 import PAIRS, per_seed_diff
from .config import load_params, path
from .stats import holm


def fit() -> dict:
    p = load_params()
    a13, change = p["amendment13"], p["stream"]["change_at"]
    L1, L2 = a13["design_lengths"]
    Lt = a13["test_length"]
    price = p["costs"]["unnecessary_retrain"]
    res: dict = {"fitted_on": a13["fit_seeds"], "lengths": [L1, L2], "test_length": Lt, "parts": {}}
    for part in a13["parts"]:
        f = path("results", "amendment13", "design", part, "runs.csv")
        if not f.exists():
            continue
        runs = pd.read_csv(f)
        runs = runs[runs.seed.isin(a13["fit_seeds"])]
        every, _ = scenarios(part)
        out = {}
        for a, b in PAIRS:
            d1 = per_seed_diff(runs[runs.batches == L1], a, b, every)
            d2 = per_seed_diff(runs[runs.batches == L2], a, b, every)
            slope = (d2 - d1) / (L2 - L1)
            icpt = d1 - slope * (L1 - change)
            pred = icpt + slope * (Lt - change)
            n = len(pred)
            se = float(pred.std(ddof=1)) * np.sqrt(1 / n + 1 / 10)
            half = max(float(stats.t.ppf(0.975, n - 1)) * se, price / len(every))
            m = float(pred.mean())
            out[f"{a}-{b}"] = {
                "slope_per_batch": round(float(slope.mean()), 4),
                "intercept": round(float(icpt.mean()), 3),
                "predicted_at_test_length": round(m, 3),
                "prediction_interval_95": [round(m - half, 3), round(m + half, 3)],
                "half_width_floor_used": bool(half == price / len(every)),
                "predicted_sign": int(np.sign(m)) if abs(m) > half else 0,
                "break_even_batches": (
                    round(float(change - icpt.mean() / slope.mean()), 1) if slope.mean() < 0 else None
                ),
            }
        res["parts"][part] = out
    path("results", "amendment13", "predictions.json").write_text(json.dumps(res, indent=2))
    return res


def main() -> None:
    p = load_params()
    a13 = p["amendment13"]
    pred = json.loads(path("results", "amendment13", "predictions.json").read_text())
    res: dict = {
        "declared_in": "docs/AMENDMENT_13.md",
        "seeds": a13["seeds"],
        "test_length": a13["test_length"],
        "parts": {},
    }
    fam = []
    for part in a13["parts"]:
        f = path("results", "amendment13", part, "runs.csv")
        if not f.exists():
            continue
        runs = pd.read_csv(f)
        runs = runs[runs.seed.isin(a13["seeds"])]
        every, _ = scenarios(part)
        tot = totals(runs, every)
        fam.append({"part": part, **compare(tot, "operational_cost", "sg_cost", "static_chow")})
        checks = {}
        for a, b in PAIRS:
            obs = per_seed_diff(runs, a, b, every)
            pr = pred["parts"][part][f"{a}-{b}"]
            lo, hi = pr["prediction_interval_95"]
            om = float(obs.mean())
            sign = pr["predicted_sign"]
            checks[f"{a}-{b}"] = {
                "observed_mean": round(om, 3),
                "predicted": pr["predicted_at_test_length"],
                "interval": [lo, hi],
                "inside_interval": bool(lo <= om <= hi),
                "sign_check": "n/a" if sign == 0 else bool(np.sign(om) == sign),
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
        res["family_M"] = fam
        allc = [c for b in res["parts"].values() for c in b["prediction_checks"].values()]
        signed = [c for c in allc if c["sign_check"] != "n/a"]
        widths = {
            part: round(
                v["sg_cost-static_chow"]["prediction_interval_95"][1]
                - v["sg_cost-static_chow"]["prediction_interval_95"][0],
                3,
            )
            for part, v in pred["parts"].items()
        }
        res["summary"] = {
            "inside_interval": sum(c["inside_interval"] for c in allc),
            "n_predictions": len(allc),
            "sign_predictions": len(signed),
            "sign_wrong": sum(not c["sign_check"] for c in signed),
            "interval_width_sg_cost_static_chow": widths,
        }
        s = res["summary"]
        s["supported"] = bool(s["inside_interval"] >= 13 and s["sign_wrong"] == 0)
    res["complete"] = set(res["parts"]) == set(a13["parts"])
    path("results", "amendment13", "analysis.json").write_text(
        json.dumps(res, indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else str(o))
    )
    if res["parts"]:
        path("docs", "RESULTS_AMENDMENT_13.md").write_text(report(res, pred))
    print(json.dumps(res.get("summary"), indent=1), json.dumps([(r["part"], r["mean_diff"], r["p_holm"]) for r in fam]))


def report(res: dict, pred: dict) -> str:
    L = [
        "# Amendment 13 results (generated by `python -m shiftguard.amendment13`)",
        "",
        f"Predictions fitted on practice seeds {pred['fitted_on'][0]}-{pred['fitted_on'][-1]} at {pred['lengths']} batches and declared",
        f"in docs/AMENDMENT_13.md before any run on seeds {res['seeds'][0]}-{res['seeds'][-1]} at {res['test_length']} batches.",
        "Differences are cost per run (seed total over the number of scenarios), mean over seeds.",
        "",
        "| Part | Pair | Predicted | 95% prediction interval | Observed | Inside | Sign |",
        "|---|---|---|---|---|---|---|",
    ]
    for part, b in res["parts"].items():
        for k, c in b["prediction_checks"].items():
            sc = c["sign_check"] if c["sign_check"] == "n/a" else ("right" if c["sign_check"] else "wrong")
            L.append(
                f"| {NAMES[part]} | {k} | {c['predicted']:+.2f} | [{c['interval'][0]:+.2f}, {c['interval'][1]:+.2f}] | "
                f"{c['observed_mean']:+.2f} | {'yes' if c['inside_interval'] else 'no'} | {sc} |"
            )
    if "summary" in res:
        s = res["summary"]
        L += [
            "",
            f"Inside the interval: {s['inside_interval']} of {s['n_predictions']}; signed predictions wrong: "
            f"{s['sign_wrong']} of {s['sign_predictions']}; declared criterion met: {s['supported']}.",
        ]
    L += [
        "",
        "## Family M: cost, sg_cost - static_chow, at the test length, two-sided",
        "",
        "| Part | Mean diff (seed total) | 95% CI | p (Holm) | seeds lower | verdict |",
        "|---|---|---|---|---|---|",
    ]
    for r in res.get("family_M", []):
        L.append(
            f"| {NAMES[r['part']]} | {r['mean_diff']:+.2f} | [{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}] | "
            f"{r['p_holm']:.3f} | {r['seeds_first_lower']}/{r['n_seeds']} | {r['verdict']} |"
        )
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "fit":
        print(json.dumps(fit(), indent=1))
    else:
        main()
