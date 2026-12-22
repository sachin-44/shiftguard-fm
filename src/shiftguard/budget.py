"""Amendment 21 (docs/AMENDMENT_21.md): how much verified evidence does a real shift need?

Amendment 20 found, against us, that on real shifts (M2AD views and illuminations, Real-IAD camera
positions, MVTec AD 2 lighting) a frozen-head refit on 200 verified images barely moved shifted balanced
accuracy, so not updating was the cheapest policy. This amendment asks whether that is a property of the
real shifts or of the budget: the same candidates and policies (Amendment 20, frozen) with 200, 1,000 and
4,000 verified shifted images, on the two real datasets whose shifted pools are large enough (M2AD,
Real-IAD; MVTec AD 2 has fewer than 200 shifted stream images per seed and is left out). It reports
shifted balanced accuracy, the declared cost, and the deployment length at which buying the labels pays.

  python -m shiftguard.budget run --part m2ad_view --seeds 2300 ...   # one job
  python -m shiftguard.budget design --part m2ad_view                  # practice seeds
  python -m shiftguard.budget                                          # analyse
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .config import load_params, path
from .simulate import build_external_world, build_world, frozen_params
from .stats import holm
from .tiered import flatten, units

PARTS = ("m2ad_view", "m2ad_light", "realiad")
VISA = {"visa_dinov2": "dinov2_vits14", "visa_clip": "clip_vitb16", "visa_siglip": "siglip_vitb16"}
POLICIES = ("no_update", "never_gate", "always_gate", "gain_gate", "calibrated_gate", "tiered", "three_tier")
# Declared in docs/AMENDMENT_21.md: (source, metric, (policy, n) a, (policy, n) b, predicted sign of a - b)
DECLARED: tuple = ()


def run(part: str, seeds: list[int], sub: str, budgets) -> list[dict]:
    p = frozen_params(load_params())
    cfg = {**p["amendment19"], **p["amendment20"]}
    rows = []
    for seed in seeds:
        if part in VISA:  # simulated shifts: the declared VisA budget only
            world, backbone, shifts, bud = (
                build_world(p, VISA[part], seed),
                VISA[part],
                cfg["shifts"],
                [cfg["n_labels"]],
            )
            n_pool = len(world.idx["stream"])
        else:
            world, backbone, shifts, bud = build_external_world(p, seed, part), "dinov2_vits14", ["shifted"], budgets
            n_pool = len(world.pools["shifted"])
        for shift in shifts:
            for n in bud:
                c = {**cfg, "n_labels": int(n)}
                for r in units(p, world, backbone, seed, shift, c, [cfg["tau"]], [cfg["reject"]], gain_gate=True):
                    rows.append({**r, "part": part, "budget": int(n), "n_pool": n_pool})
    d = path("results", "amendment21", sub, "x").parent
    (d / f"{part}_{seeds[0]}_{seeds[-1]}.json").write_text(json.dumps(rows, indent=1))
    return rows


def frame(rows) -> pd.DataFrame:
    df = flatten(rows)
    for k in ("part", "budget"):
        df[k] = [r[k] for r in rows for _ in r["policies"]]
    return df


def summarise(df: pd.DataFrame, horizon: int, label_price: float, harm_price: float) -> dict:
    out = {}
    base = df[df.policy == "no_update"].set_index(["seed", "part", "source", "budget"])
    for (n, k), v in df.groupby(["budget", "policy"]):
        v = v.set_index(["seed", "part", "source", "budget"])
        err = (v.cost - v.labels * label_price - v.harmful * harm_price) / horizon
        gain = (base.cost.reindex(v.index) / horizon - err).mean()  # error rate removed, per item
        out[f"{k}@{n}"] = {
            "ba_shifted": round(float(v.ba_shifted.mean()), 4),
            "ba_gain_vs_no_update": round(float((v.ba_shifted - base.ba_shifted.reindex(v.index)).mean()), 4),
            "harmful_share": round(float(v.harmful.mean()), 4),
            "labels": round(float(v.labels.mean()), 1),
            "cost": round(float(v.cost.mean()), 2),
            "error_rate_removed": round(float(gain), 5),
            "breakeven_items": (
                round(float(v.labels.mean() * label_price / gain)) if gain > 1e-9 and v.labels.mean() > 0 else None
            ),
            "refused_share": round(float(v["refused"].mean()), 4)
            if "refused" in v and v["refused"].notna().any()
            else None,
        }
    return out


def main() -> None:
    from scipy import stats

    p = load_params()
    a, costs = p["amendment21"], p["costs"]
    rows = []
    for f in sorted(path("results", "amendment21", "runs").glob("*.json")):
        rows += json.loads(f.read_text())
    res: dict = {"declared_in": "docs/AMENDMENT_21.md", "seeds": a["seeds"], "budgets": a["budgets"], "n_units": 0}
    rows = [r for r in rows if r["seed"] in a["seeds"]]
    if rows:
        df = frame(rows)
        hz = p["amendment19"]["horizon_items"]
        args = (hz, costs["verified_label"], costs["harmful_update"])
        res["n_units"] = len(rows)
        res["clean"] = summarise(df[df.source == "clean"], *args)
        res["by_part_clean"] = {k: summarise(g, *args) for k, g in df[df.source == "clean"].groupby("part")}
        res["all_sources"] = summarise(df, *args)
        res["noise_clean_by_budget"] = {
            int(n): round(float(np.mean([r["noise"] for r in rows if r["source"] == "clean" and r["budget"] == n])), 4)
            for n in a["budgets"]
        }
        fam = []
        for source, metric, (pa, na), (pb, nb), sign in DECLARED:
            g = df if source == "all" else df[df.source == source]
            A = g[(g.policy == pa) & (g.budget == na)].groupby("seed")[metric].mean()
            B = g[(g.policy == pb) & (g.budget == nb)].groupby("seed")[metric].mean()
            d = (A - B.reindex(A.index)).to_numpy()
            pv = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
            fam.append(
                {
                    "source": source,
                    "metric": metric,
                    "a": f"{pa}@{na}",
                    "b": f"{pb}@{nb}",
                    "predicted_sign": sign,
                    "mean_diff_per_seed": round(float(d.mean()), 4),
                    "seeds_a_higher": int((d > 0).sum()),
                    "n_seeds": len(d),
                    "p_value": pv,
                }
            )
        for r, pa_ in zip(fam, holm([r["p_value"] for r in fam]), strict=True):
            r["p_holm"] = pa_
            r["as_predicted"] = bool(pa_ < 0.05 and np.sign(r["mean_diff_per_seed"]) == r["predicted_sign"])
        res["family_U"] = fam
        res["supported"] = all(r["as_predicted"] for r in fam) if fam else None
    path("results", "amendment21", "analysis.json").write_text(json.dumps(res, indent=2))
    if rows:
        path("docs", "RESULTS_AMENDMENT_21.md").write_text(report(res))
    print(json.dumps({k: res.get(k) for k in ("n_units", "clean", "family_U", "supported")}, indent=1))


def report(res: dict) -> str:
    L = [
        "# Amendment 21 results (generated by `python -m shiftguard.budget`)",
        "",
        f"Declared in docs/AMENDMENT_21.md before any run on seeds {res['seeds'][0]}-{res['seeds'][-1]}; {res['n_units']} units "
        "(seed x real dataset x candidate source x label budget; DINOv2).",
        "",
        "## Correctly labelled candidates, by label budget",
        "",
        "| Policy @ budget | BA shifted | BA gain vs no update | Harmful | Labels | Cost | Refused | Break-even items |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for k, v in res["clean"].items():
        L.append(
            f"| {k} | {v['ba_shifted']:.3f} | {v['ba_gain_vs_no_update']:+.3f} | {v['harmful_share']:.1%} | {v['labels']:.0f} | "
            f"{v['cost']:.1f} | {'' if v['refused_share'] is None else format(v['refused_share'], '.0%')} | {v['breakeven_items'] or 'never'} |"
        )
    L += ["", f"Mean noise estimate of correctly labelled candidates, by budget: {res['noise_clean_by_budget']}.", ""]
    L += [
        "## By dataset (correct labels, deploy every candidate)",
        "",
        "| Dataset | " + " | ".join(f"n={n}" for n in res["budgets"]) + " |",
    ]
    L.append("|---" * (len(res["budgets"]) + 1) + "|")
    for part, v in res["by_part_clean"].items():
        L.append(
            f"| {part} | "
            + " | ".join(f"{v[f'never_gate@{n}']['ba_gain_vs_no_update']:+.3f} BA" for n in res["budgets"])
            + " |"
        )
    if res.get("family_U"):
        L += [
            "",
            "## Family U (per-seed means, Wilcoxon, two-sided, Holm)",
            "",
            "| Source | Metric | Comparison | Predicted | Mean difference per seed | Seeds first higher | Holm p | As predicted |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in res["family_U"]:
            L.append(
                f"| {r['source']} | {r['metric']} | {r['a']} - {r['b']} | {'higher' if r['predicted_sign'] > 0 else 'lower'} | "
                f"{r['mean_diff_per_seed']:+.4f} | {r['seeds_a_higher']}/{r['n_seeds']} | {r['p_holm']:.3f} | {'yes' if r['as_predicted'] else 'no'} |"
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
    cfg = load_params()["amendment21"]
    if a.cmd == "run":
        run(a.part, a.seeds, "runs", cfg["budgets"])
    elif a.cmd == "design":
        run(a.part, a.seeds or cfg["design_seeds"], "design", cfg["budgets"])
    else:
        main()
