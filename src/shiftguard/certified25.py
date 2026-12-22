"""Amendment 25 (docs/AMENDMENT_25.md): can the 5% promise be shown, not just met on average?

Amendment 23's certified gate (nominal alpha 0.05) promoted 4.5% of non-improving candidates, but the 95%
upper bound (6.6%) did not rule out a rate above 5%, and the bootstrap bound is approximate. Here the
same gate runs at a nominal alpha of 0.025, fixed in advance as a margin for the approximation, on twice
as many fresh seeds, and the declared claim is that the 95% upper bound on the rate is below 5%.
Everything else is Amendment 23's code (certified.py, re-pointed at amendment25).

Runs Amendment 21/22's candidates and policies with the certified gate added (src/shiftguard/certify.py),
on simulated (VisA) and real (M2AD, Real-IAD) shifts, and checks the guarantee directly: among candidates
whose true gain on the held-out shifted test split is not positive, the share the certified gate
promotes must be at most alpha.

  python -m shiftguard.certified25 run --part visa_dinov2 --seeds 2500 ...   # one job
  python -m shiftguard.certified25 design --part m2ad_view                    # practice seeds
  python -m shiftguard.certified25                                            # analyse
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest

from .budget import VISA, run
from .config import load_params, path
from .stats import holm

POLICIES = (
    "no_update",
    "never_gate",
    "always_gate",
    "three_tier",
    "calibrated_gate",
    "certified_exact",
    "certified_bootstrap",
    "certified_signflip",
)
# Declared in docs/AMENDMENT_25.md. Guarantee tests: (setting, rule); comparison tests as in earlier amendments.
RULE = "signflip"  # chosen on practice seeds 100-102 (docs/AMENDMENT_25.md)
DECLARED = (
    ("visa", "harmful", "certified_signflip", "never_gate", -1),
    ("visa", "ba_shifted", "certified_signflip", "no_update", 1),
)


def load(sub: str) -> list[dict]:
    rows = []
    for f in sorted(path("results", "amendment25", sub, "x").parent.glob("*.json")):
        rows += json.loads(f.read_text())
    for r in rows:
        r["setting"] = "visa" if r["part"] in VISA else "real"
        r["true_gain"] = r["policies"]["never_gate"]["ba_shifted"] - r["policies"]["no_update"]["ba_shifted"]
    return rows


def frame(rows) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "seed": r["seed"],
                "setting": r["setting"],
                "part": r["part"],
                "source": r["source"],
                "policy": k,
                "true_gain": r["true_gain"],
                **{m: r["policies"][k][m] for m in ("ba_shifted", "harmful", "labels", "cost", "updated")},
            }
            for r in rows
            for k in POLICIES
        ]
    )


def guarantee(df: pd.DataFrame, policy: str, alpha: float) -> dict:
    """Promotion rate among candidates whose true shifted-test BA gain is not positive."""
    g = df[(df.policy == policy) & (df.true_gain <= 0)]
    n, k = int(len(g)), int(g.updated.sum())
    upper = 1.0 if k == n else float(beta.ppf(0.95, k + 1, n - k)) if n else None
    h = df[(df.policy == policy) & (df.true_gain < -0.01)]
    return {
        "n_not_improving": n,
        "promoted": k,
        "rate": round(k / n, 4) if n else None,
        "upper95": round(upper, 4) if upper is not None else None,
        "p_rate_above_alpha": float(binomtest(k, n, alpha, alternative="greater").pvalue) if n else None,
        "n_harmful_if_deployed": int(len(h)),
        "harmful_promoted": int(h.updated.sum()),
    }


def summarise(df: pd.DataFrame) -> dict:
    return {
        k: {
            "ba_shifted": round(float(v.ba_shifted.mean()), 4),
            "harmful_share": round(float(v.harmful.mean()), 4),
            "updated_share": round(float(v.updated.mean()), 4),
            "labels": round(float(v.labels.mean()), 1),
            "cost": round(float(v.cost.mean()), 2),
        }
        for k, v in df.groupby("policy")
    }


def analyse(rows, alpha) -> dict:
    df = frame(rows)
    res = {
        "n_units": len(rows),
        "n_units_by_setting": {s: int((g.policy == "no_update").sum()) for s, g in df.groupby("setting")},
        "by_setting": {s: summarise(g) for s, g in df.groupby("setting")},
        "by_setting_source": {f"{s}/{src}": summarise(g) for (s, src), g in df.groupby(["setting", "source"])},
        "guarantee": {
            f"{s}/{pol}": guarantee(g, pol, alpha)
            for s, g in [("all", df), *df.groupby("setting")]
            for pol in (
                "always_gate",
                "three_tier",
                "calibrated_gate",
                "certified_exact",
                "certified_bootstrap",
                "certified_signflip",
            )
        },
    }
    return res, df


def main(sub: str = "runs") -> None:
    from scipy import stats

    a = load_params()["amendment25"]
    seeds = a["seeds"] if sub == "runs" else a["design_seeds"]
    rows = [r for r in load(sub) if r["seed"] in seeds]
    res: dict = {
        "declared_in": "docs/AMENDMENT_25.md",
        "seeds": seeds,
        "alpha": a["alpha"],
        "rule": a.get("rule"),
        "n_units": 0,
    }
    if rows:
        out, df = analyse(rows, a["alpha"])
        res.update(out)
        gr = res["guarantee"][f"all/certified_{RULE}"]
        res["guarantee_point_prediction"] = {
            "predicted": f"95% upper bound on the promotion rate among non-improving candidates below {a['alpha']}",
            "observed": gr["rate"],
            "upper95": gr["upper95"],
            "held": bool(gr["upper95"] is not None and gr["upper95"] < a["alpha"]),
        }
        fam = []
        for setting, metric, a_, b_, sign in DECLARED:
            g = df[df.setting == setting] if setting != "all" else df
            per = g.groupby(["seed", "policy"])[metric].mean().unstack("policy")
            d = (per[a_] - per[b_]).to_numpy()
            pv = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
            fam.append(
                {
                    "test": f"{setting} {metric}: {a_} - {b_}",
                    "p_value": pv,
                    "observed": round(float(d.mean()), 4),
                    "predicted": "lower" if sign < 0 else "higher",
                    "sign": sign,
                    "seeds_a_higher": int((d > 0).sum()),
                }
            )
        for r, pa in zip(fam, holm([r["p_value"] for r in fam]), strict=True):
            r["p_holm"] = pa
            r["as_predicted"] = bool(pa < 0.05 and ("sign" not in r or np.sign(r["observed"]) == r["sign"]))
        res["family_W"] = fam
        res["supported"] = bool(res["guarantee_point_prediction"]["held"] and all(r["as_predicted"] for r in fam))
    name = "analysis.json" if sub == "runs" else "design.json"
    path("results", "amendment25", name).write_text(json.dumps(res, indent=2))
    if rows and sub == "runs":
        path("docs", "RESULTS_AMENDMENT_25.md").write_text(report(res))
    print(
        json.dumps({k: res.get(k) for k in ("n_units", "by_setting", "guarantee", "family_W", "supported")}, indent=1)[
            :6000
        ]
    )


NAMES = {
    "no_update": "No update",
    "never_gate": "Deploy every candidate",
    "always_gate": "ShiftGuard gate (tuned thresholds)",
    "three_tier": "Three-tier gate (A20)",
    "calibrated_gate": "Calibrated gate (A21)",
    "certified_exact": "Certified gate, exact bound",
    "certified_bootstrap": "Certified gate, bootstrap bound",
    "certified_signflip": "Certified gate, sign-flip test",
}


def report(res: dict) -> str:
    L = [
        "# Amendment 25 results (generated by `python -m shiftguard.certified25`)",
        "",
        f"Declared in docs/AMENDMENT_25.md before any run on seeds {res['seeds'][0]}-{res['seeds'][-1]}; units "
        f"{res['n_units_by_setting']}; alpha = {res['alpha']}; declared rule: {res['rule']}.",
        "",
    ]
    for s, title in (
        ("visa", "Simulated shifts (VisA, three backbones, eight shifts)"),
        ("real", "Real shifts (M2AD, Real-IAD; DINOv2)"),
    ):
        if s in res["by_setting"]:
            L += [
                f"## {title}",
                "",
                "| Policy | BA shifted | Harmful | Updated | Labels | Cost |",
                "|---|---|---|---|---|---|",
            ]
            for k in POLICIES:
                v = res["by_setting"][s][k]
                L.append(
                    f"| {NAMES[k]} | {v['ba_shifted']:.3f} | {v['harmful_share']:.1%} | {v['updated_share']:.1%} | {v['labels']:.0f} | {v['cost']:.1f} |"
                )
            L.append("")
    L += [
        "## The guarantee: promotions among candidates that do not improve shifted test BA",
        "",
        "| Setting / policy | Not improving | Promoted | Rate | 95% upper bound | Harmful if deployed | Of those promoted |",
        "|---|---|---|---|---|---|---|",
    ]
    for k, g in res["guarantee"].items():
        L.append(
            f"| {k} | {g['n_not_improving']} | {g['promoted']} | {g['rate']} | {g['upper95']} | {g['n_harmful_if_deployed']} | {g['harmful_promoted']} |"
        )
    if res.get("guarantee_point_prediction"):
        g = res["guarantee_point_prediction"]
        L += [
            "",
            f"Declared point prediction: {g['predicted']}. Observed {g['observed']} (95% upper bound {g['upper95']}): "
            f"{'held' if g['held'] else 'did not hold'}.",
        ]
    if res.get("family_W"):
        L += [
            "",
            "## Family W (Holm)",
            "",
            "| Test | Predicted | Observed | Holm p | As predicted |",
            "|---|---|---|---|---|",
        ]
        for r in res["family_W"]:
            L.append(
                f"| {r['test']} | {r['predicted']} | {r['observed']} | {r['p_holm']:.3f} | {'yes' if r['as_predicted'] else 'no'} |"
            )
        L += [
            "",
            f"**Declared hypothesis {'supported' if res['supported'] else 'NOT supported'}** (point prediction held and both tests as predicted, Holm p < 0.05).",
        ]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="analyse")
    ap.add_argument("--part")
    ap.add_argument("--seeds", type=int, nargs="+")
    a = ap.parse_args()
    cfg = load_params()["amendment25"]
    if a.cmd == "run":
        run(a.part, a.seeds, "runs", cfg["budgets"], "amendment25", certified=cfg["alpha_nominal"])
    elif a.cmd == "design":
        run(
            a.part,
            a.seeds or cfg["design_seeds"],
            "design",
            cfg["budgets"],
            "amendment25",
            certified=cfg["alpha_nominal"],
        )
    elif a.cmd == "design-analyse":
        main("design")
    else:
        main()
