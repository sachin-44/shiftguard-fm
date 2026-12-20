"""Amendment 15 (docs/AMENDMENT_15.md): an early-warning predictor, per deployment, of whether labels
and retraining will pay.

Amendments 12-14 predicted the MEAN cost difference over ten seeds. Amendment 14 found that the CLIP
miss came from a few seeds where the never-retrain model was hit hard, which a population mean cannot
see coming. Here each deployment's own first `early_length` batches (exact prefixes, since every
policy is causal) predict its own cost difference at a longer length:

    D_hat(L) = D_early + s_hat (L - early_length),   s_hat = alpha + beta * r_early,
    r_early  = D_early / (early_length - change_at)  (the cost difference per batch since the change)

with alpha and beta fitted per part by least squares on seeds already used by Amendments 12-14. The
model form is chosen by leave-one-group-out cross-validation on those seeds only.

  python -m shiftguard.amendment15 fit     # design on used seeds; writes results/amendment15/model.json
  python -m shiftguard.amendment15         # test the declared model on the fresh seeds
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy import stats

from .amendment2 import compare, totals, verdict
from .amendment8 import NAMES, scenarios
from .amendment12 import per_seed_diff
from .config import load_params, path
from .stats import holm

PAIR = ("sg_cost", "static_chow")
FORMS = ("persistence", "population", "regression")


def _early_runs(part: str) -> pd.DataFrame:
    fs = [
        path("results", "amendment13", "design", part, "runs.csv"),
        path("results", "amendment15", "design", part, "runs.csv"),
    ]
    return pd.concat([pd.read_csv(f) for f in fs if f.exists()])


def _long_runs(part: str) -> pd.DataFrame:
    fs = [
        path("results", "amendment14", "design", part, "runs.csv"),  # 110-119 at 144
        path("results", "amendment12", part, "runs.csv"),  # 1500-1509 at 144
        path("results", "amendment13", part, "runs.csv"),  # 1600-1609 at 216
        path("results", "amendment14", part, "runs.csv"),  # 1700-1709 at 216
    ]
    return pd.concat([pd.read_csv(f) for f in fs if f.exists()])


def pool(part: str) -> pd.DataFrame:
    """One row per used seed: its early difference and its long-run difference (cost per run)."""
    p = load_params()
    a15, every = p["amendment15"], scenarios(part)[0]
    E = p["amendment15"]["early_length"]
    early, long_ = _early_runs(part), _long_runs(part)
    rows = []
    for L, seeds in a15["fit_pool"].items():
        for s in seeds:
            e = early[(early.seed == s) & (early.batches == E)]
            g = long_[(long_.seed == s) & (long_.batches == int(L))]
            if e.empty or g.empty:
                continue
            rows.append(
                {
                    "seed": s,
                    "group": s // 100 if s >= 1000 else 1,
                    "L": int(L),
                    "d_early": float(per_seed_diff(e, *PAIR, every).iloc[0]),
                    "d_long": float(per_seed_diff(g, *PAIR, every).iloc[0]),
                }
            )
    return pd.DataFrame(rows)


def _features(df: pd.DataFrame, E: int, change: int) -> tuple[np.ndarray, np.ndarray]:
    r = df.d_early.to_numpy() / (E - change)
    s = (df.d_long.to_numpy() - df.d_early.to_numpy()) / (df.L.to_numpy() - E)
    return r, s


def fit_form(form: str, r: np.ndarray, s: np.ndarray) -> dict:
    n = len(s)
    if form == "persistence":  # the early per-batch difference simply carries on
        res = s - r
        return {
            "alpha": 0.0,
            "beta": 1.0,
            "sigma": float(np.sqrt(np.mean(res**2))),
            "n": n,
            "r_mean": float(r.mean()),
            "sxx": float(((r - r.mean()) ** 2).sum()),
            "df": n,
        }
    if form == "population":  # every deployment gets the pooled late slope
        return {
            "alpha": float(s.mean()),
            "beta": 0.0,
            "sigma": float(s.std(ddof=1)),
            "n": n,
            "r_mean": float(r.mean()),
            "sxx": float(((r - r.mean()) ** 2).sum()),
            "df": n - 1,
        }
    sxx = float(((r - r.mean()) ** 2).sum())
    beta = float(((r - r.mean()) * (s - s.mean())).sum() / sxx) if sxx > 0 else 0.0
    alpha = float(s.mean() - beta * r.mean())
    res = s - alpha - beta * r
    return {
        "alpha": alpha,
        "beta": beta,
        "sigma": float(np.sqrt((res**2).sum() / max(n - 2, 1))),
        "n": n,
        "r_mean": float(r.mean()),
        "sxx": sxx,
        "df": n - 2,
    }


def predict(m: dict, d_early: np.ndarray, L: int, E: int, change: int, floor: float) -> dict:
    """Per-deployment prediction of D(L) with a 95% prediction interval, and the same for the mean
    over the given deployments. The half width never falls below `floor` (one unnecessary retrain
    spread over the scenarios), as in Amendments 13 and 14."""
    d_early = np.asarray(d_early, float)
    r = d_early / (E - change)
    k = len(r)
    pred = d_early + (m["alpha"] + m["beta"] * r) * (L - E)
    t = float(stats.t.ppf(0.975, max(m["df"], 1)))
    lev = (r - m["r_mean"]) ** 2 / m["sxx"] if m["sxx"] > 0 else 0 * r
    se_one = m["sigma"] * np.sqrt(1 + 1 / m["n"] + lev) * (L - E)
    half_one = np.maximum(t * se_one, floor)
    rbar = r.mean()
    lev_m = (rbar - m["r_mean"]) ** 2 / m["sxx"] if m["sxx"] > 0 else 0.0
    se_mean = m["sigma"] * np.sqrt(1 / k + 1 / m["n"] + lev_m) * (L - E)
    half_mean = max(t * se_mean, floor)
    return {"per_seed": pred, "per_seed_half": half_one, "mean": float(pred.mean()), "mean_half": float(half_mean)}


def fit() -> dict:
    """Design on used seeds only: choose the model form by leave-one-group-out cross-validation
    (mean absolute error of each held-out seed's long-run difference, all parts), then fit the
    chosen form on every used seed per part."""
    p = load_params()
    a15, change, price = p["amendment15"], p["stream"]["change_at"], p["costs"]["unnecessary_retrain"]
    E = a15["early_length"]
    cv: dict = {f: [] for f in FORMS}
    cover: dict = {f: [] for f in FORMS}
    parts: dict = {}
    for part in a15["parts"]:
        df = pool(part)
        if df.empty:
            continue
        floor = price / len(scenarios(part)[0])
        scale = max(float(df.d_long.std(ddof=1)), floor)  # parts differ in scale: errors in part SDs
        for g in sorted(df.group.unique()):
            tr, te = df[df.group != g], df[df.group == g]
            r, s = _features(tr, E, change)
            for f in FORMS:
                m = fit_form(f, r, s)
                for L in sorted(te.L.unique()):
                    x = te[te.L == L]
                    pr = predict(m, x.d_early.to_numpy(), int(L), E, change, floor)
                    err = np.abs(pr["per_seed"] - x.d_long.to_numpy())
                    cv[f] += list(err / scale)
                    cover[f] += list(err <= pr["per_seed_half"])
        r, s = _features(df, E, change)
        parts[part] = {"n_used_seeds": len(df), "fits": {f: fit_form(f, r, s) for f in FORMS}}
    cv_mae = {f: round(float(np.mean(v)), 4) for f, v in cv.items()}
    chosen = min(FORMS, key=lambda f: cv_mae[f])
    res = {
        "early_length": E,
        "test_length": a15["test_length"],
        "fitted_on": {str(k): v for k, v in a15["fit_pool"].items()},
        "cv_mean_abs_error_in_part_sds": cv_mae,
        "cv_per_seed_coverage": {f: round(float(np.mean(v)), 3) for f, v in cover.items()},
        "chosen_form": chosen,
        "parts": {
            k: {"n_used_seeds": v["n_used_seeds"], "model": v["fits"][chosen], "all_forms": v["fits"]}
            for k, v in parts.items()
        },
    }
    path("results", "amendment15", "model.json").write_text(json.dumps(res, indent=2))
    return res


def main() -> None:
    p = load_params()
    a15, change, price = p["amendment15"], p["stream"]["change_at"], p["costs"]["unnecessary_retrain"]
    E, Lt = a15["early_length"], a15["test_length"]
    model = json.loads(path("results", "amendment15", "model.json").read_text())
    res: dict = {
        "declared_in": "docs/AMENDMENT_15.md",
        "seeds": a15["seeds"],
        "test_length": Lt,
        "form": model["chosen_form"],
        "parts": {},
    }
    fam, inside_seed, n_seed = [], 0, 0
    for part in a15["parts"]:
        f = path("results", "amendment15", part, "runs.csv")
        if not f.exists() or part not in model["parts"]:
            continue
        runs = pd.read_csv(f)
        runs = runs[runs.seed.isin(a15["seeds"])]
        every = scenarios(part)[0]
        floor = price / len(every)
        e, g = runs[runs.batches == E], runs[runs.batches == Lt]
        de, dl = per_seed_diff(e, *PAIR, every), per_seed_diff(g, *PAIR, every)
        seeds = sorted(set(de.index) & set(dl.index))
        de, dl = de.loc[seeds], dl.loc[seeds]
        pr = predict(model["parts"][part]["model"], de.to_numpy(), Lt, E, change, floor)
        ins = np.abs(dl.to_numpy() - pr["per_seed"]) <= pr["per_seed_half"]
        inside_seed += int(ins.sum())
        n_seed += len(ins)
        om = float(dl.mean())
        sign = int(np.sign(pr["mean"])) if abs(pr["mean"]) > pr["mean_half"] else 0
        rho = (
            float(stats.spearmanr(pr["per_seed"], dl.to_numpy())[0])
            if dl.nunique() > 1 and len(set(pr["per_seed"])) > 1
            else float("nan")
        )
        tot = totals(g, every)
        fam.append({"part": part, **compare(tot, "operational_cost", *PAIR)})
        big = np.abs(dl.to_numpy()) > floor
        cpr = tot.groupby("policy").operational_cost.mean() / len(every)
        res["parts"][part] = {
            "n_seeds": len(seeds),
            "cost_per_run": cpr.round(3).to_dict(),
            "saving_share_sg_cost_vs_static_chow": round(float(1 - cpr["sg_cost"] / cpr["static_chow"]), 4),
            "observed_mean": round(om, 3),
            "predicted_mean": round(pr["mean"], 3),
            "interval": [round(pr["mean"] - pr["mean_half"], 3), round(pr["mean"] + pr["mean_half"], 3)],
            "inside_interval": bool(abs(om - pr["mean"]) <= pr["mean_half"]),
            "sign_check": "n/a" if sign == 0 else bool(np.sign(om) == sign),
            "per_seed_inside": int(ins.sum()),
            "spearman_per_seed": None if np.isnan(rho) else round(rho, 3),
            "per_seed_sign_right": int((np.sign(pr["per_seed"]) == np.sign(dl.to_numpy()))[big].sum()),
            "per_seed_sign_n": int(big.sum()),
            "per_seed": [
                {
                    "seed": int(s),
                    "early": round(float(a), 3),
                    "predicted": round(float(b), 3),
                    "half": round(float(h), 3),
                    "observed": round(float(o), 3),
                }
                for s, a, b, h, o in zip(seeds, de, pr["per_seed"], pr["per_seed_half"], dl, strict=True)
            ],
        }
    if fam:
        for r, pa in zip(fam, holm([r["p_value"] for r in fam]), strict=True):
            r["p_holm"] = pa
            r["verdict"] = verdict(pa, r["mean_diff"])
        res["family_O"] = fam
        b = res["parts"].values()
        signed = [x for x in b if x["sign_check"] != "n/a"]
        winners = [k for k in ("visa_dinov2", "visa_clip", "visa_siglip", "ksdd2", "mvtec2") if k in res["parts"]]
        rhos = [res["parts"][k]["spearman_per_seed"] for k in winners]
        s = {
            "parts_inside": sum(x["inside_interval"] for x in b),
            "n_parts": len(res["parts"]),
            "sign_predictions": len(signed),
            "sign_wrong": sum(not x["sign_check"] for x in signed),
            "per_seed_inside": inside_seed,
            "n_deployments": n_seed,
            "ranking_parts_rho_at_least_0_5": sum(r is not None and r >= 0.5 for r in rhos),
            "ranking_parts": len(winners),
            "per_seed_sign_right": sum(x["per_seed_sign_right"] for x in b),
            "per_seed_sign_n": sum(x["per_seed_sign_n"] for x in b),
            "visa_clip_inside": bool(res["parts"].get("visa_clip", {}).get("inside_interval", False)),
        }
        s["C1_mean"] = bool(s["parts_inside"] >= 7 and s["sign_wrong"] == 0)
        s["C2_per_deployment"] = bool(s["per_seed_inside"] >= int(np.ceil(0.8 * s["n_deployments"])))
        s["C3_ranking"] = bool(s["ranking_parts_rho_at_least_0_5"] >= 4)
        s["supported"] = bool(s["C1_mean"] and s["C2_per_deployment"] and s["C3_ranking"])
        res["summary"] = s
    res["complete"] = set(res["parts"]) == set(a15["parts"])
    path("results", "amendment15", "analysis.json").write_text(
        json.dumps(res, indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else str(o))
    )
    if res["parts"]:
        path("docs", "RESULTS_AMENDMENT_15.md").write_text(report(res, model))
    print(json.dumps(res.get("summary"), indent=1), json.dumps([(r["part"], r["mean_diff"], r["p_holm"]) for r in fam]))


def report(res: dict, model: dict) -> str:
    L = [
        "# Amendment 15 results (generated by `python -m shiftguard.amendment15`)",
        "",
        f"Model form `{model['chosen_form']}`, chosen by cross-validation on seeds already used and declared in",
        f"docs/AMENDMENT_15.md before any run on seeds {res['seeds'][0]}-{res['seeds'][-1]}. Each fresh deployment's own first",
        f"{model['early_length']} batches predict its cost difference sg_cost - static_chow at {res['test_length']} batches",
        "(cost per run, seed total over the number of scenarios).",
        "",
        "| Part | Observed mean | Predicted mean [95% interval] | In | Deployments inside | Spearman |",
        "|---|---|---|---|---|---|",
    ]
    for part, b in res["parts"].items():
        rho = "n/a" if b["spearman_per_seed"] is None else f"{b['spearman_per_seed']:.2f}"
        L.append(
            f"| {NAMES[part]} | {b['observed_mean']:+.2f} | {b['predicted_mean']:+.2f} [{b['interval'][0]:+.2f}, {b['interval'][1]:+.2f}] | "
            f"{'yes' if b['inside_interval'] else 'no'} | {b['per_seed_inside']}/{b['n_seeds']} | {rho} |"
        )
    if "summary" in res:
        s = res["summary"]
        L += [
            "",
            f"- Part means inside their interval: {s['parts_inside']}/{s['n_parts']}; signed predictions wrong: {s['sign_wrong']}/{s['sign_predictions']} (C1 {'met' if s['C1_mean'] else 'not met'}).",
            f"- Deployments inside their own interval: {s['per_seed_inside']}/{s['n_deployments']} (C2, needs 80%: {'met' if s['C2_per_deployment'] else 'not met'}).",
            f"- Parts where retraining paid before with Spearman at least 0.5: {s['ranking_parts_rho_at_least_0_5']}/{s['ranking_parts']} (C3, needs 4: {'met' if s['C3_ranking'] else 'not met'}).",
            f"- Deployment signs right where the observed difference exceeds the floor: {s['per_seed_sign_right']}/{s['per_seed_sign_n']} (descriptive).",
            f"- **Declared hypothesis {'supported' if s['supported'] else 'NOT supported'}.**",
            "",
            "## Family O: sg_cost against static_chow at the test length (Holm over the parts)",
            "",
            "| Part | Mean difference (seed total) | 95% CI | Holm p | Verdict |",
            "|---|---|---|---|---|",
        ]
        for r in res["family_O"]:
            L.append(
                f"| {NAMES[r['part']]} | {r['mean_diff']:+.1f} | [{r['ci95_low']:+.1f}, {r['ci95_high']:+.1f}] | {r['p_holm']:.3f} | {r['verdict']} |"
            )
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    fit() if sys.argv[1:] == ["fit"] else main()
