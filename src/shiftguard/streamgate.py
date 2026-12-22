"""Amendment 24 (docs/AMENDMENT_24.md): the certified gate inside the full streaming controller.

Amendment 23 tested the certified promotion rule on one-shot candidates. Here it replaces the tuned gate
inside the full ShiftGuard loop (drift checks, the cost-aware review rule, retraining, promotion, artifact
parity and rollback) on the Amendment 8 streams: every part (VisA with three backbones, KSDD2,
MVTec AD 2, M2AD views and illuminations, Real-IAD) and every scenario, sudden, slow and partial. Each
seed runs the same streams twice: once with the tuned gate (as in Amendment 8) and once with
`controller.gate.mode: certified` (suffix `_cert`). Nothing else changes.

  python -m shiftguard.streamgate run --part visa_dinov2 --seed 2600     # one job (CI)
  python -m shiftguard.streamgate design-analyse                        # practice seeds
  python -m shiftguard.streamgate                                       # analyse
"""

from __future__ import annotations

import argparse
import copy
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import simulate as S
from .amendment8 import PARTS, params_for, scenarios
from .config import load_params, path
from .stats import holm

GATED = ["drift_gate_chow", "ddm_gate_chow", "sg_chow"]
POLICIES = ["static_chow", "drift_only_chow", *GATED]
# Declared in docs/AMENDMENT_24.md: (metric, a, b, predicted sign of a - b), per-seed means over every
# part and scenario
DECLARED = (
    ("harmful_updates", "drift_gate_chow_cert", "drift_gate_chow", -1),
    ("harmful_updates", "sg_chow_cert", "drift_only_chow", -1),
    ("harmful_updates", "sg_chow_cert", "sg_chow", -1),
)


def _one(p: dict, part: str, seed: int, scenario: str, mode: str) -> list:
    backbone, ext = PARTS[part]
    q = copy.deepcopy(p)
    pols = POLICIES if mode == "tuned" else GATED
    if mode == "certified":
        q["controller"]["gate"] = {
            **q["controller"]["gate"],
            "mode": "certified",
            "alpha": q["amendment23"]["alpha"],
            "seed": seed,
        }
    rows = S.run_seed(q, backbone, seed, scenarios=[scenario], policies=pols, external=ext or False)[0]
    for r in rows:
        if mode == "certified":
            r["policy"] = r["policy"] + "_cert"
        r["part"] = part
    return rows


def run(part: str, seed: int, sub: str = "runs", n_jobs: int = 4) -> None:
    p = params_for(part)
    p["amendment23"] = load_params()["amendment23"]
    every, _ = scenarios(part)
    jobs = [(sc, m) for sc in every for m in ("tuned", "certified")]
    out = Parallel(n_jobs=n_jobs)(delayed(_one)(p, part, seed, sc, m) for sc, m in jobs)
    df = pd.DataFrame([r for o in out for r in o])
    d = path("results", "amendment24", sub, "x").parent
    df.to_csv(d / f"{part}_{seed}.csv", index=False)
    print(df.groupby("policy")[["operational_cost", "harmful_updates"]].mean().round(2).to_string())


def load(sub: str, seeds) -> pd.DataFrame:
    fs = sorted(path("results", "amendment24", sub, "x").parent.glob("*.csv"))
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()
    return df[df.seed.isin(seeds)] if len(df) else df


def summarise(df: pd.DataFrame) -> dict:
    keys = ("operational_cost", "harmful_updates", "promotions", "blocked", "rollbacks", "decision_errors")
    return {k: {m: round(float(g[m].mean()), 3) for m in keys if m in g} for k, g in df.groupby("policy")}


def main(sub: str = "runs") -> None:
    from scipy import stats

    a = load_params()["amendment24"]
    seeds = a["seeds"] if sub == "runs" else a["design_seeds"]
    df = load(sub, seeds)
    res: dict = {"declared_in": "docs/AMENDMENT_24.md", "seeds": seeds, "n_rows": int(len(df))}
    if len(df):
        res["parts"] = sorted(df.part.unique().tolist())
        res["by_policy"] = summarise(df)
        res["by_part"] = {k: summarise(g) for k, g in df.groupby("part")}
        per = df.groupby(["seed", "policy"])[["operational_cost", "harmful_updates"]].mean()
        fam = []
        for metric, a_, b_, sign in DECLARED:
            m = per[metric].unstack("policy")
            d = (m[a_] - m[b_]).to_numpy()
            pv = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
            fam.append(
                {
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
        res["family_X"] = fam
        res["supported"] = all(r["as_predicted"] for r in fam) if fam else None
    name = "analysis.json" if sub == "runs" else "design.json"
    path("results", "amendment24", name).write_text(json.dumps(res, indent=2))
    if len(df) and sub == "runs":
        path("docs", "RESULTS_AMENDMENT_24.md").write_text(report(res))
    print(json.dumps({k: res.get(k) for k in ("n_rows", "by_policy", "family_X", "supported")}, indent=1))


NAMES = {
    "static_chow": "Never retrain (review rule)",
    "drift_only_chow": "Retrain on every alarm, no gate",
    "drift_gate_chow": "Retrain on alarm, tuned gate",
    "drift_gate_chow_cert": "Retrain on alarm, certified gate",
    "ddm_gate_chow": "DDM, tuned gate",
    "ddm_gate_chow_cert": "DDM, certified gate",
    "sg_chow": "ShiftGuard, tuned gate",
    "sg_chow_cert": "ShiftGuard, certified gate",
}


def report(res: dict) -> str:
    L = [
        "# Amendment 24 results (generated by `python -m shiftguard.streamgate`)",
        "",
        f"Declared in docs/AMENDMENT_24.md before any run on seeds {res['seeds'][0]}-{res['seeds'][-1]}; parts {res['parts']}; "
        f"{res['n_rows']} policy runs (every Amendment 8 scenario per part).",
        "",
        "| Policy | Cost per run | Harmful updates | Promotions | Blocked | Rollbacks |",
        "|---|---|---|---|---|---|",
    ]
    for k, nm in NAMES.items():
        v = res["by_policy"].get(k)
        if v:
            L.append(
                f"| {nm} | {v['operational_cost']:.1f} | {v['harmful_updates']:.3f} | {v['promotions']:.2f} | {v['blocked']:.2f} | {v['rollbacks']:.2f} |"
            )
    L += [
        "",
        "## By part (cost; harmful updates per run)",
        "",
        "| Part | " + " | ".join(NAMES[k] for k in NAMES) + " |",
        "|---" * (len(NAMES) + 1) + "|",
    ]
    for part, v in res["by_part"].items():
        L.append(
            f"| {part} | "
            + " | ".join(
                f"{v[k]['operational_cost']:.1f}; {v[k]['harmful_updates']:.2f}" if k in v else "" for k in NAMES
            )
            + " |"
        )
    if res.get("family_X"):
        L += [
            "",
            "## Family X (per-seed means over every part and scenario, Wilcoxon, two-sided, Holm)",
            "",
            "| Metric | Comparison | Predicted | Mean difference per seed | Seeds first higher | Holm p | As predicted |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in res["family_X"]:
            L.append(
                f"| {r['metric']} | {r['a']} - {r['b']} | {'higher' if r['predicted_sign'] > 0 else 'lower'} | {r['mean_diff_per_seed']:+.4f} | "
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
    ap.add_argument("--seed", type=int)
    ap.add_argument("--sub", default="runs")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.part, a.seed, a.sub)
    elif a.cmd == "design-analyse":
        main("design")
    else:
        main()
