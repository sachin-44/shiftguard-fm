"""Amendment 14 (docs/AMENDMENT_14.md): the cost model with a learning-curve term.

Amendment 13's linear model, fitted at 24 and 72 batches, under-predicted the saving on VisA with
CLIP at 216 batches: the saving per batch kept growing after 72 batches. Amendment 14 measures the
saving per batch on the LATEST fitted segment (72 to 144 batches) and extrapolates from 144:
D(L) = D(144) + b_late (L - 144). The linear model of Amendment 13 is kept as the comparison.
Practice seeds 110-119 (runs at 24 and 72 from Amendment 13, at 144 from this amendment); fresh
test seeds 1700-1709 at 216 batches.

  python -m shiftguard.amendment14 fit     # fit both models on the practice-seed runs
  python -m shiftguard.amendment14         # test the declared predictions on the fresh seeds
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


def _design(part: str) -> pd.DataFrame | None:
    fs = [
        path("results", "amendment13", "design", part, "runs.csv"),
        path("results", "amendment14", "design", part, "runs.csv"),
    ]
    if not all(f.exists() for f in fs):
        return None
    return pd.concat([pd.read_csv(f) for f in fs])


def _interval(pred: pd.Series, floor: float) -> tuple[float, float, bool]:
    n = len(pred)
    se = float(pred.std(ddof=1)) * np.sqrt(1 / n + 1 / 10)
    half = max(float(stats.t.ppf(0.975, n - 1)) * se, floor)
    return float(pred.mean()), half, half == floor


def fit() -> dict:
    p = load_params()
    a14 = p["amendment14"]
    L1, L2, L3 = a14["design_lengths"]
    Lt = a14["test_length"]
    price = p["costs"]["unnecessary_retrain"]
    res: dict = {"fitted_on": a14["fit_seeds"], "lengths": [L1, L2, L3], "test_length": Lt, "parts": {}}
    for part in a14["parts"]:
        runs = _design(part)
        if runs is None:
            continue
        runs = runs[runs.seed.isin(a14["fit_seeds"])]
        every, _ = scenarios(part)
        floor = price / len(every)
        out = {}
        for a, b in PAIRS:
            d = {L: per_seed_diff(runs[runs.batches == L], a, b, every) for L in (L1, L2, L3)}
            late = (d[L3] - d[L2]) / (L3 - L2)
            early = (d[L2] - d[L1]) / (L2 - L1)
            models = {
                "learning_curve": d[L3] + late * (Lt - L3),  # primary
                "linear": d[L1] + early * (Lt - L1),  # Amendment 13's model, same fitting seeds
            }
            o = {"slope_early": round(float(early.mean()), 4), "slope_late": round(float(late.mean()), 4)}
            for name, pr in models.items():
                m, half, fl = _interval(pr, floor)
                o[name] = {
                    "predicted_at_test_length": round(m, 3),
                    "prediction_interval_95": [round(m - half, 3), round(m + half, 3)],
                    "half_width_floor_used": bool(fl),
                    "predicted_sign": int(np.sign(m)) if abs(m) > half else 0,
                }
            out[f"{a}-{b}"] = o
        res["parts"][part] = out
    path("results", "amendment14", "predictions.json").write_text(json.dumps(res, indent=2))
    return res


def main() -> None:
    p = load_params()
    a14 = p["amendment14"]
    pred = json.loads(path("results", "amendment14", "predictions.json").read_text())
    res: dict = {
        "declared_in": "docs/AMENDMENT_14.md",
        "seeds": a14["seeds"],
        "test_length": a14["test_length"],
        "parts": {},
    }
    fam = []
    for part in a14["parts"]:
        f = path("results", "amendment14", part, "runs.csv")
        if not f.exists():
            continue
        runs = pd.read_csv(f)
        runs = runs[runs.seed.isin(a14["seeds"])]
        every, _ = scenarios(part)
        tot = totals(runs, every)
        fam.append({"part": part, **compare(tot, "operational_cost", "sg_cost", "static_chow")})
        checks = {}
        for a, b in PAIRS:
            om = float(per_seed_diff(runs, a, b, every).mean())
            c = {"observed_mean": round(om, 3)}
            for name in ("learning_curve", "linear"):
                pr = pred["parts"][part][f"{a}-{b}"][name]
                lo, hi = pr["prediction_interval_95"]
                sign = pr["predicted_sign"]
                c[name] = {
                    "predicted": pr["predicted_at_test_length"],
                    "interval": [lo, hi],
                    "inside_interval": bool(lo <= om <= hi),
                    "sign_check": "n/a" if sign == 0 else bool(np.sign(om) == sign),
                    "abs_error": round(abs(om - pr["predicted_at_test_length"]), 3),
                }
            checks[f"{a}-{b}"] = c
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
        res["family_N"] = fam
        summ = {}
        for name in ("learning_curve", "linear"):
            allc = [c[name] for b in res["parts"].values() for c in b["prediction_checks"].values()]
            signed = [c for c in allc if c["sign_check"] != "n/a"]
            s = {
                "inside_interval": sum(c["inside_interval"] for c in allc),
                "n_predictions": len(allc),
                "sign_predictions": len(signed),
                "sign_wrong": sum(not c["sign_check"] for c in signed),
                "mean_abs_error_sg_cost_static_chow": round(
                    float(
                        np.mean(
                            [
                                b["prediction_checks"]["sg_cost-static_chow"][name]["abs_error"]
                                for b in res["parts"].values()
                            ]
                        )
                    ),
                    3,
                ),
            }
            s["supported"] = bool(s["inside_interval"] >= 13 and s["sign_wrong"] == 0)
            summ[name] = s
        summ["learning_curve_closer_parts"] = sum(
            b["prediction_checks"]["sg_cost-static_chow"]["learning_curve"]["abs_error"]
            < b["prediction_checks"]["sg_cost-static_chow"]["linear"]["abs_error"]
            for b in res["parts"].values()
        )
        clip = res["parts"].get("visa_clip", {}).get("prediction_checks", {}).get("sg_cost-static_chow", {})
        summ["fix_helps"] = bool(
            summ["learning_curve"]["mean_abs_error_sg_cost_static_chow"]
            < summ["linear"]["mean_abs_error_sg_cost_static_chow"]
            and clip.get("learning_curve", {}).get("inside_interval", False)
        )
        res["summary"] = summ
    res["complete"] = set(res["parts"]) == set(a14["parts"])
    path("results", "amendment14", "analysis.json").write_text(
        json.dumps(res, indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else str(o))
    )
    if res["parts"]:
        path("docs", "RESULTS_AMENDMENT_14.md").write_text(report(res, pred))
    print(json.dumps(res.get("summary"), indent=1), json.dumps([(r["part"], r["mean_diff"], r["p_holm"]) for r in fam]))


def report(res: dict, pred: dict) -> str:
    L = [
        "# Amendment 14 results (generated by `python -m shiftguard.amendment14`)",
        "",
        f"Predictions fitted on practice seeds {pred['fitted_on'][0]}-{pred['fitted_on'][-1]} at {pred['lengths']} batches and declared",
        f"in docs/AMENDMENT_14.md before any run on seeds {res['seeds'][0]}-{res['seeds'][-1]} at {res['test_length']} batches.",
        "Differences are cost per run (seed total over the number of scenarios), mean over seeds.",
        "",
        "| Part | Pair | Observed | Learning-curve model [95% interval] | In | Linear model [95% interval] | In |",
        "|---|---|---|---|---|---|---|",
    ]
    for part, b in res["parts"].items():
        for k, c in b["prediction_checks"].items():
            lc, li = c["learning_curve"], c["linear"]
            L.append(
                f"| {NAMES[part]} | {k} | {c['observed_mean']:+.2f} | {lc['predicted']:+.2f} [{lc['interval'][0]:+.2f}, {lc['interval'][1]:+.2f}] | "
                f"{'yes' if lc['inside_interval'] else 'no'} | {li['predicted']:+.2f} [{li['interval'][0]:+.2f}, {li['interval'][1]:+.2f}] | "
                f"{'yes' if li['inside_interval'] else 'no'} |"
            )
    if "summary" in res:
        for name in ("learning_curve", "linear"):
            s = res["summary"][name]
            L += [
                "",
                f"{name}: inside {s['inside_interval']} of {s['n_predictions']}; signed predictions wrong {s['sign_wrong']} of "
                f"{s['sign_predictions']}; mean absolute error (sg_cost - static_chow) {s['mean_abs_error_sg_cost_static_chow']:.2f}; "
                f"declared criterion met: {s['supported']}.",
            ]
        L.append(
            f"\nThe learning-curve model was closer on {res['summary']['learning_curve_closer_parts']} of 8 parts."
        )
        L.append(
            "Declared test that the fix helps (smaller mean error AND VisA CLIP inside its interval): "
            f"{res['summary']['fix_helps']}."
        )
    L += [
        "",
        "## Family N: cost, sg_cost - static_chow, at the test length, two-sided",
        "",
        "| Part | Mean diff (seed total) | 95% CI | p (Holm) | seeds lower | verdict |",
        "|---|---|---|---|---|---|",
    ]
    for r in res.get("family_N", []):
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
