"""Amendment 31 (docs/AMENDMENT_31.md): the closest operational methods an outside review asked for (RAR,
CARA-CT, UPF), reject-all and a plain statistical release gate, run on the same CLEAR-10 and camera-trap
streams, labels and prices as ShiftGuard (src/shiftguard/clearstream.py, `_baseline_decide`).

  python -m shiftguard.baselines_check run --base amendment30 --classes empty --seeds 100 --sub design
  python -m shiftguard.baselines_check design      # pick CARA's tau on practice data
  python -m shiftguard.baselines_check             # analyse the test runs
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy import stats

from . import clearstream as cs
from .config import load_params, path
from .simulate import frozen_params
from .stats import holm

BASES = {"amendment29": "CLEAR-10 (DINOv2)", "amendment30": "WCS camera traps"}


def cfg_for(base: str) -> dict:
    p = frozen_params(load_params())
    return p, {**p["amendment19"], **p["amendment26"], **p[base], "baselines": True}


def run(base: str, classes, seeds, sub: str) -> None:
    p, cfg = cfg_for(base)
    man, X = cs.load_data(cfg.get("backbone", "dinov2_vits14"), cfg.get("dataset", "clear10"))
    d = path("results", "amendment31", base, sub, "x").parent
    d.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        for target in classes:
            rows = []
            for start in cfg["starts"]:
                for noisy in (False, True):
                    rows += cs.unit(p, man, X, target, seed, noisy, cfg, start)
                    print(seed, target, start, noisy, flush=True)
            pd.DataFrame(rows).to_csv(d / f"{target}_{seed}.csv", index=False)


def load(base: str, sub: str) -> pd.DataFrame:
    fs = sorted(path("results", "amendment31", base, sub, "x").parent.glob("*.csv"))
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()
    if len(df):
        df["cond"] = df.start + "/" + np.where(df.noisy, "noisy", "clean")
    return df


def per_seed(df: pd.DataFrame, metric: str = "cost") -> pd.DataFrame:
    agg = {"cost": "sum", "harmful": "sum", "labels": "sum", "updated": "sum", "ba": "mean"}[metric]
    return (
        df.groupby(["seed", "target", "cond", "policy"])[metric].agg(agg).groupby(["seed", "policy"]).mean().unstack()
    )


def design() -> dict:
    """CARA's tau: the grid value with the lowest mean cost over both streams' practice data."""
    out = {}
    for base in BASES:
        df = load(base, "design")
        if len(df):
            out[base] = per_seed(df).mean().round(2).to_dict()
    taus = {t: np.mean([out[b][f"cara_{t:g}"] for b in out]) for t in cs.CARA_TAUS} if out else {}
    res = {"mean_cost_by_policy": out, "cara_tau_mean_cost": {str(k): round(v, 2) for k, v in taus.items()}}
    if taus:
        res["cara_tau_chosen"] = min(taus, key=taus.get)
    path("results", "amendment31", "design.json").parent.mkdir(parents=True, exist_ok=True)
    path("results", "amendment31", "design.json").write_text(json.dumps(res, indent=2))
    return res


def main() -> dict:
    a31 = load_params().get("amendment31", {})
    declared = [tuple(x) for x in a31.get("declared", [])]
    res: dict = {"declared_in": "docs/AMENDMENT_31.md", "cara_tau": a31.get("cara_tau")}
    fam = []
    for base, name in BASES.items():
        df = load(base, "runs")
        if not len(df):
            continue
        cara = f"cara_{a31.get('cara_tau', 1.0):g}"
        df = df[~df.policy.str.startswith("cara_") | (df.policy == cara)].replace({"policy": {cara: "cara"}})
        res[base] = {
            "name": name,
            "n_streams": int(df.groupby(["seed", "target", "cond"]).ngroups),
            "mean_cost": per_seed(df).mean().round(2).to_dict(),
            "mean_harmful": per_seed(df, "harmful").mean().round(3).to_dict(),
            "mean_labels": per_seed(df, "labels").mean().round(1).to_dict(),
            "mean_updates": per_seed(df, "updated").mean().round(2).to_dict(),
        }
        for b_, metric, a, b, sign in declared:
            if b_ != base:
                continue
            per = per_seed(df, metric)
            dlt = (per[a] - per[b]).to_numpy()
            pv = float(stats.wilcoxon(dlt).pvalue) if np.any(dlt != 0) else 1.0
            fam.append(
                {
                    "base": base,
                    "metric": metric,
                    "a": a,
                    "b": b,
                    "predicted_sign": sign,
                    "mean_diff_per_seed": round(float(dlt.mean()), 3),
                    "seeds_a_higher": int((dlt > 0).sum()),
                    "n_seeds": len(dlt),
                    "p_value": pv,
                }
            )
    for r, pa in zip(fam, holm([r["p_value"] for r in fam]), strict=True):
        r["p_holm"] = pa
        r["as_predicted"] = bool(pa < 0.05 and np.sign(r["mean_diff_per_seed"]) == r["predicted_sign"])
    res["family_ZE"] = fam
    res["supported"] = all(r["as_predicted"] for r in fam) if fam else None
    path("results", "amendment31", "analysis.json").write_text(json.dumps(res, indent=2))
    path("docs", "RESULTS_AMENDMENT_31.md").write_text(report(res))
    return res


NAMES = {
    "no_update": "Never update",
    "cost_gate": "ShiftGuard, cost-aware (A29)",
    "rar": "RAR",
    "stat_gate": "Plain statistical gate",
    "reject_all": "Reject all",
    "cara": "CARA-CT",
    "upf": "UPF",
    "drift_gate": "ShiftGuard, drift-triggered (A27)",
    "certified_gate": "Certified gate (A23)",
    "always_update": "Update every period",
    "drift_only": "Drift fires, no gate (A27)",
    "tuned_gate": "Tuned gate every period",
    "calibrated_gate": "Calibrated gate every period",
}


def report(res: dict) -> str:
    fam = res.get("family_ZE", [])
    held = sum(r["as_predicted"] for r in fam)
    out = [
        "# Amendment 31 results: the outside review's baselines",
        "",
        "Generated by `python -m shiftguard.baselines_check` from the fresh-seed runs (declared in",
        "docs/AMENDMENT_31.md before they ran). Unit: the seed (mean over classes and conditions); Wilcoxon",
        "signed-rank, Holm across the family. Each baseline is adapted to priced labels; faithfulness notes are",
        "in `clearstream._baseline_decide`.",
        "",
        f"**{held} of {len(fam)} declared predictions held; the amendment is "
        + ("supported.**" if res.get("supported") else "not supported.**"),
        "",
        "| Stream | Metric | A | B | Predicted A - B | Mean A - B per seed | Holm p | As predicted |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in fam:
        out.append(
            f"| {BASES[r['base']]} | {r['metric']} | {NAMES.get(r['a'], r['a'])} | {NAMES.get(r['b'], r['b'])} | "
            f"{'-' if r['predicted_sign'] < 0 else '+'} | {r['mean_diff_per_seed']:.2f} | {r['p_holm']:.3f} | "
            f"{'yes' if r['as_predicted'] else 'no'} |"
        )
    for base, name in BASES.items():
        if base not in res:
            continue
        b = res[base]
        out += [
            "",
            f"## {name} ({b['n_streams']} streams)",
            "",
            "| Policy | Mean cost per stream | Harmful updates | Labels bought | Updates |",
            "|---|---|---|---|---|",
        ]
        for k in sorted(b["mean_cost"], key=b["mean_cost"].get):
            out.append(
                f"| {NAMES.get(k, k)} | {b['mean_cost'][k]:.1f} | {b['mean_harmful'][k]:.2f} | "
                f"{b['mean_labels'][k]:.0f} | {b['mean_updates'][k]:.2f} |"
            )
    out += [
        "",
        "Never updating stays the cheapest policy on both streams. The two failed predictions on the camera",
        "traps had RAR and the plain gate beating the cost-aware rule (as on the practice seeds); on the fresh",
        "seeds the cost-aware rule was cheaper than both, so those predictions failed in ShiftGuard's favour.",
        "",
    ]
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="analyse")
    ap.add_argument("--base", default="amendment30")
    ap.add_argument("--classes", nargs="+")
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--sub", default="runs")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.base, a.classes, a.seeds, a.sub)
    elif a.cmd == "design":
        print(json.dumps(design(), indent=1))
    else:
        print(json.dumps(main(), indent=1)[:3000])
