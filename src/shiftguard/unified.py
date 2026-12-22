"""Amendment 22 (docs/AMENDMENT_22.md): one gate that predicts how hard correct labels are to fit.

Amendments 19 to 21 left two gates that each win in one setting. The three-tier gate (Amendment 20) is
cheapest on simulated shifts because it skips the gate's 120 extra labels for candidates whose own labels
look clean, and refuses those whose labels look wrong; but under real shifts even correct labels look
noisy, so it refuses every candidate. The calibrated gate (Amendment 21) fixes that by measuring the noise
estimate against the same estimate on the gate's verified holdout, but always buys the holdout. This
amendment predicts that reference from label-free signals available before any gate label is bought (the
deployed model's uncertainty on the shifted images and on clean reference images, and the noise estimate
on the clean calibration labels it already has), and uses the predicted excess to choose the tier:
deploy directly, refuse, or send to the calibrated gate.

  python -m shiftguard.unified run --part visa_dinov2 --seeds 2400 ...   # one job
  python -m shiftguard.unified design --part m2ad_view                    # practice seeds
  python -m shiftguard.unified                                            # analyse
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .budget import VISA, run
from .config import load_params, path
from .stats import holm

FEATURES = ("uncert_shift", "uncert_ref", "noise_cal")
BASELINES = ("no_update", "never_gate", "always_gate", "tiered", "three_tier", "calibrated_gate")
# Declared in docs/AMENDMENT_22.md: (setting, source, metric, a, b, predicted sign of a - b), per-seed means
DECLARED = (
    ("visa", "all", "cost", "unified", "calibrated_gate", -1),
    ("real", "all", "cost", "unified", "calibrated_gate", -1),
    ("real", "all", "cost", "unified", "three_tier", -1),
    ("visa", "all", "harmful", "unified", "never_gate", -1),
)


def load(sub: str) -> list[dict]:
    rows = []
    for f in sorted(path("results", "amendment22", sub, "x").parent.glob("*.json")):
        rows += json.loads(f.read_text())
    for r in rows:
        r["setting"] = "visa" if r["part"] in VISA else "real"
    return rows


def fit_reference(rows: list[dict]) -> dict:
    """Least squares: holdout noise estimate (correct labels under the shift) from label-free features."""
    X = np.array([[1.0] + [r[f] for f in FEATURES] for r in rows])
    y = np.array([r["noise_ref"] for r in rows])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    return {
        "coef": dict(zip(("intercept", *FEATURES), [round(float(c), 5) for c in coef], strict=True)),
        "r2": round(float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)), 4),
    }


def predict_ref(r: dict, model: dict) -> float:
    c = model["coef"]
    return c["intercept"] + sum(c[f] * r[f] for f in FEATURES)


def unified(r: dict, model: dict, t_direct: float, t_refuse: float, label_price: float) -> dict:
    """Outcome of the unified gate for one unit, built from the outcomes the run recorded."""
    pol = r["policies"]
    if r["noise"] is None:  # label-free candidate: always gated (its labels are the model's own)
        return {**pol["calibrated_gate"], "tier": "gate"}
    excess = r["noise"] - predict_ref(r, model)
    if excess <= t_direct:
        return {**pol["never_gate"], "tier": "direct"}
    if excess >= t_refuse:
        n = pol["never_gate"]["labels"]
        base = pol["no_update"]
        return {**base, "labels": n, "cost": round(base["cost"] + n * label_price, 2), "tier": "refuse"}
    return {**pol["calibrated_gate"], "tier": "gate"}


def frame(rows, model, t_direct, t_refuse, label_price) -> pd.DataFrame:
    out = []
    for r in rows:
        pols = {k: r["policies"][k] for k in BASELINES}
        pols["unified"] = unified(r, model, t_direct, t_refuse, label_price)
        for k, v in pols.items():
            out.append(
                {
                    "seed": r["seed"],
                    "setting": r["setting"],
                    "part": r["part"],
                    "source": r["source"],
                    "policy": k,
                    "tier": v.get("tier"),
                    **{m: v[m] for m in ("ba_shifted", "harmful", "labels", "cost")},
                }
            )
    return pd.DataFrame(out)


def summarise(df: pd.DataFrame) -> dict:
    return {
        k: {
            "ba_shifted": round(float(v.ba_shifted.mean()), 4),
            "harmful_share": round(float(v.harmful.mean()), 4),
            "labels": round(float(v.labels.mean()), 1),
            "cost": round(float(v.cost.mean()), 2),
        }
        for k, v in df.groupby("policy")
    }


def design() -> dict:
    p = load_params()
    a, price = p["amendment22"], p["costs"]["verified_label"]
    rows = [r for r in load("design") if r["seed"] in a["design_seeds"]]
    model = fit_reference(rows)
    grid = []
    for td in a["direct_grid"]:
        for tr in a["refuse_grid"]:
            if tr <= td:
                continue
            df = frame(rows, model, td, tr, price)
            u = df[df.policy == "unified"]
            per = u.groupby("setting").cost.mean()
            grid.append(
                {
                    "t_direct": td,
                    "t_refuse": tr,
                    "cost_visa": round(float(per["visa"]), 2),
                    "cost_real": round(float(per["real"]), 2),
                    "cost_mean": round(float(per.mean()), 2),
                    "harmful": round(float(u.harmful.mean()), 4),
                }
            )
    best = min(grid, key=lambda g: (g["cost_mean"], -g["t_refuse"], g["t_direct"]))
    df = frame(rows, model, best["t_direct"], best["t_refuse"], price)
    res = {
        "model": model,
        "grid": grid,
        "chosen": {"t_direct": best["t_direct"], "t_refuse": best["t_refuse"]},
        "by_setting": {s: summarise(g) for s, g in df.groupby("setting")},
        "by_setting_source": {f"{s}/{src}": summarise(g) for (s, src), g in df.groupby(["setting", "source"])},
        "tiers": {
            f"{s}/{src}": g[g.policy == "unified"].tier.value_counts(normalize=True).round(3).to_dict()
            for (s, src), g in df.groupby(["setting", "source"])
        },
    }
    path("results", "amendment22", "design.json").write_text(json.dumps(res, indent=2))
    return res


def main() -> None:
    from scipy import stats

    p = load_params()
    a, price = p["amendment22"], p["costs"]["verified_label"]
    D = json.loads(path("results", "amendment22", "design.json").read_text())
    model, td, tr = D["model"], a["t_direct"], a["t_refuse"]
    rows = [r for r in load("runs") if r["seed"] in a["seeds"]]
    res: dict = {
        "declared_in": "docs/AMENDMENT_22.md",
        "seeds": a["seeds"],
        "t_direct": td,
        "t_refuse": tr,
        "model": model,
        "n_units": len(rows),
    }
    if rows:
        df = frame(rows, model, td, tr, price)
        res["n_units_by_setting"] = {s: int((g.policy == "unified").sum()) for s, g in df.groupby("setting")}
        res["by_setting"] = {s: summarise(g) for s, g in df.groupby("setting")}
        res["by_setting_source"] = {f"{s}/{src}": summarise(g) for (s, src), g in df.groupby(["setting", "source"])}
        res["by_part"] = {k: summarise(g) for k, g in df.groupby("part")}
        res["tiers"] = {
            f"{s}/{src}": g[g.policy == "unified"].tier.value_counts(normalize=True).round(3).to_dict()
            for (s, src), g in df.groupby(["setting", "source"])
        }
        fit = fit_reference(rows)
        res["reference_fit_on_test_r2"] = fit["r2"]
        fam = []
        for setting, source, metric, a_, b_, sign in DECLARED:
            g = df[df.setting == setting]
            g = g if source == "all" else g[g.source == source]
            per = g.groupby(["seed", "policy"])[metric].mean().unstack("policy")
            d = (per[a_] - per[b_]).to_numpy()
            pv = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
            fam.append(
                {
                    "setting": setting,
                    "source": source,
                    "metric": metric,
                    "a": a_,
                    "b": b_,
                    "predicted_sign": sign,
                    "mean_diff_per_seed": round(float(d.mean()), 4),
                    "seeds_a_higher": int((d > 0).sum()),
                    "n_seeds": len(d),
                    "p_value": pv,
                }
            )
        for r, pa in zip(fam, holm([r["p_value"] for r in fam]), strict=True):
            r["p_holm"] = pa
            r["as_predicted"] = bool(pa < 0.05 and np.sign(r["mean_diff_per_seed"]) == r["predicted_sign"])
        res["family_V"] = fam
        res["supported"] = all(r["as_predicted"] for r in fam) if fam else None
    path("results", "amendment22", "analysis.json").write_text(json.dumps(res, indent=2))
    if rows:
        path("docs", "RESULTS_AMENDMENT_22.md").write_text(report(res))
    print(json.dumps({k: res.get(k) for k in ("n_units", "by_setting", "family_V", "supported")}, indent=1))


NAMES = {
    "no_update": "No update",
    "never_gate": "Deploy every candidate",
    "always_gate": "Gate (absolute noise check)",
    "tiered": "Tiered gate (A19)",
    "three_tier": "Three-tier gate (A20)",
    "calibrated_gate": "Calibrated gate (A21)",
    "unified": "Unified gate (A22)",
}


def report(res: dict) -> str:
    L = [
        "# Amendment 22 results (generated by `python -m shiftguard.unified`)",
        "",
        f"Declared in docs/AMENDMENT_22.md before any run on seeds {res['seeds'][0]}-{res['seeds'][-1]}; units "
        f"{res['n_units_by_setting']}; tiers: direct if predicted excess <= {res['t_direct']}, refuse if >= {res['t_refuse']}.",
        "",
    ]
    for s, title in (
        ("visa", "Simulated shifts (VisA, three backbones, eight shifts)"),
        ("real", "Real shifts (M2AD, Real-IAD; DINOv2)"),
    ):
        if s in res["by_setting"]:
            L += [f"## {title}", "", "| Policy | BA shifted | Harmful | Labels | Cost |", "|---|---|---|---|---|"]
            for k in (*BASELINES, "unified"):
                v = res["by_setting"][s][k]
                L.append(
                    f"| {NAMES[k]} | {v['ba_shifted']:.3f} | {v['harmful_share']:.1%} | {v['labels']:.0f} | {v['cost']:.1f} |"
                )
            L.append("")
    L += [
        f"Tier shares of the unified gate by setting and source: {res['tiers']}.",
        "",
        f"Reference model (fitted on practice seeds): {res['model']}; R^2 of the same fit on the test seeds: "
        f"{res['reference_fit_on_test_r2']}.",
        "",
    ]
    if res.get("family_V"):
        L += [
            "## Family V (per-seed means, Wilcoxon, two-sided, Holm)",
            "",
            "| Setting | Source | Metric | Comparison | Predicted | Mean difference per seed | Seeds first higher | Holm p | As predicted |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for r in res["family_V"]:
            L.append(
                f"| {r['setting']} | {r['source']} | {r['metric']} | {r['a']} - {r['b']} | "
                f"{'higher' if r['predicted_sign'] > 0 else 'lower'} | {r['mean_diff_per_seed']:+.4f} | "
                f"{r['seeds_a_higher']}/{r['n_seeds']} | {r['p_holm']:.3f} | {'yes' if r['as_predicted'] else 'no'} |"
            )
        L += [
            "",
            f"**Declared hypothesis {'supported' if res['supported'] else 'NOT supported'}** (all as predicted, Holm p < 0.05).",
        ]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="analyse")
    ap.add_argument("--part")
    ap.add_argument("--seeds", type=int, nargs="+")
    a = ap.parse_args()
    cfg = load_params()["amendment22"]
    if a.cmd == "run":
        run(a.part, a.seeds, "runs", cfg["budgets"], "amendment22")
    elif a.cmd == "design":
        run(a.part, a.seeds or cfg["design_seeds"], "design", cfg["budgets"], "amendment22")
    elif a.cmd == "fit":
        print(json.dumps(design(), indent=1)[:4000])
    else:
        main()
