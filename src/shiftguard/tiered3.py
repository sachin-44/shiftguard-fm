"""Amendment 20 (docs/AMENDMENT_20.md): a three-tier gate, and the tiered gate on real shifts.

Amendment 19's tiered gate deployed verified candidates with clean-looking labels directly and gated the
rest. Two results were left open. Against us, gating a candidate trained on clearly wrong labels cost more
than not updating at all, so the gate's 120 labels were wasted there. And the tiered gate was tested on
simulated VisA shifts only. This amendment adds a third tier, refusing a verified candidate outright when
its own labels' noise estimate is at least `reject` (no gate labels bought), and tests the tiered and
three-tier gates on real shifts: MVTec AD 2 lighting, M2AD views and illuminations, Real-IAD camera
positions (DINOv2; aggregates only).

  python -m shiftguard.tiered3 run --part visa_dinov2 --seeds 2200 ...   # one job
  python -m shiftguard.tiered3 design --part visa_dinov2                  # practice seeds
  python -m shiftguard.tiered3                                            # analyse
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

PARTS = {
    "visa_dinov2": ("visa", "dinov2_vits14"),
    "visa_clip": ("visa", "clip_vitb16"),
    "visa_siglip": ("visa", "siglip_vitb16"),
    "mvtec2": ("real", "dinov2_vits14"),
    "m2ad_view": ("real", "dinov2_vits14"),
    "m2ad_light": ("real", "dinov2_vits14"),
    "realiad": ("real", "dinov2_vits14"),
}
POLICIES = ("no_update", "never_gate", "always_gate", "tiered", "three_tier")
# Declared in docs/AMENDMENT_20.md: (setting, metric, a, b, predicted sign of a - b), per-seed means
DECLARED = (
    ("visa", "cost", "three_tier", "tiered", -1),
    ("real", "cost", "three_tier", "tiered", -1),
    ("real", "cost", "three_tier", "always_gate", -1),
    ("real", "harmful", "three_tier", "never_gate", -1),
)


def run(part: str, seeds: list[int], sub: str, rejects) -> list[dict]:
    p = frozen_params(load_params())
    cfg = {**p["amendment19"], **p["amendment20"]}
    setting, backbone = PARTS[part]
    rows = []
    for seed in seeds:
        if setting == "visa":
            world = build_world(p, backbone, seed)
            shifts = cfg["shifts"]
        else:
            world = build_external_world(p, seed, part)
            shifts = ["shifted"]
        for shift in shifts:
            for r in units(p, world, backbone, seed, shift, cfg, [cfg["tau"]], rejects):
                rows.append({**r, "part": part, "setting": setting})
    d = path("results", "amendment20", sub, "x").parent
    (d / f"{part}_{seeds[0]}_{seeds[-1]}.json").write_text(json.dumps(rows, indent=1))
    return rows


def _flat(rows) -> pd.DataFrame:
    df = flatten(rows)
    df["part"] = [r["part"] for r in rows for _ in r["policies"]]
    df["setting"] = [r["setting"] for r in rows for _ in r["policies"]]
    return df


def summarise(df: pd.DataFrame) -> dict:
    return {
        k: {
            "ba_shifted": round(float(v.ba_shifted.mean()), 4),
            "harmful_share": round(float(v.harmful.mean()), 4),
            "harmful_n": int(v.harmful.sum()),
            "labels": round(float(v.labels.mean()), 1),
            "cost": round(float(v.cost.mean()), 2),
            "n": int(len(v)),
        }
        for k, v in df.groupby("policy")
    }


def main() -> None:
    from scipy import stats

    a = load_params()["amendment20"]
    rows = []
    for f in sorted(path("results", "amendment20", "runs").glob("*.json")):
        rows += json.loads(f.read_text())
    res: dict = {"declared_in": "docs/AMENDMENT_20.md", "seeds": a["seeds"], "reject": a["reject"], "n_units": 0}
    rows = [r for r in rows if r["seed"] in a["seeds"]]
    if rows:
        df = _flat(rows)
        res["n_units"] = len(rows)
        res["n_units_by_setting"] = {s: int(len(g) / len(POLICIES)) for s, g in df.groupby("setting")}
        res["by_setting"] = {s: summarise(g) for s, g in df.groupby("setting")}
        res["by_part"] = {s: summarise(g) for s, g in df.groupby("part")}
        res["by_setting_source"] = {f"{s}/{src}": summarise(g) for (s, src), g in df.groupby(["setting", "source"])}
        t = df[df.policy == "three_tier"]
        res["three_tier_refused_share"] = {
            f"{s}/{src}": round(float(g.refused.mean()), 4) for (s, src), g in t.groupby(["setting", "source"])
        }
        fam = []
        for setting, metric, a_, b_, sign in DECLARED:
            g = df[df.setting == setting]
            per_seed = g.groupby(["seed", "policy"])[["harmful", "cost"]].mean().unstack("policy")
            d = (per_seed[metric][a_] - per_seed[metric][b_]).to_numpy()
            pv = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
            fam.append(
                {
                    "setting": setting,
                    "metric": metric,
                    "a": a_,
                    "b": b_,
                    "predicted_sign": sign,
                    "mean_diff_per_seed": round(float(d.mean()), 4),
                    "seeds_a_lower": int((d < 0).sum()),
                    "n_seeds": len(d),
                    "p_value": pv,
                }
            )
        for r, pa in zip(fam, holm([r["p_value"] for r in fam]), strict=True):
            r["p_holm"] = pa
            r["as_predicted"] = bool(pa < 0.05 and np.sign(r["mean_diff_per_seed"]) == r["predicted_sign"])
        res["family_T"] = fam
        res["supported"] = all(r["as_predicted"] for r in fam)
    path("results", "amendment20", "analysis.json").write_text(json.dumps(res, indent=2))
    if rows:
        path("docs", "RESULTS_AMENDMENT_20.md").write_text(report(res))
    print(json.dumps({k: res.get(k) for k in ("n_units", "by_setting", "family_T", "supported")}, indent=1))


NAMES = {
    "no_update": "No update",
    "never_gate": "Deploy every candidate",
    "always_gate": "Gate every candidate",
    "tiered": "Tiered gate (Amendment 19)",
    "three_tier": "Three-tier gate",
}


def report(res: dict) -> str:
    L = [
        "# Amendment 20 results (generated by `python -m shiftguard.tiered3`)",
        "",
        f"Declared in docs/AMENDMENT_20.md before any run on seeds {res['seeds'][0]}-{res['seeds'][-1]}; "
        f"{res['n_units']} units ({res['n_units_by_setting']}), reject threshold {res['reject']}.",
        "",
    ]
    for s, title in (
        ("visa", "Simulated shifts (VisA, three backbones, eight shifts)"),
        ("real", "Real shifts (DINOv2)"),
    ):
        if s not in res["by_setting"]:
            continue
        L += [f"## {title}", "", "| Policy | BA shifted | Harmful updates | Labels | Cost |", "|---|---|---|---|---|"]
        for k in POLICIES:
            v = res["by_setting"][s][k]
            L.append(
                f"| {NAMES[k]} | {v['ba_shifted']:.3f} | {v['harmful_n']} ({v['harmful_share']:.1%}) | {v['labels']:.0f} | {v['cost']:.1f} |"
            )
        L.append("")
    L += [
        "## By dataset or backbone (cost; harmful share)",
        "",
        "| Part | " + " | ".join(NAMES[k] for k in POLICIES) + " |",
    ]
    L.append("|---" * (len(POLICIES) + 1) + "|")
    for part, v in res["by_part"].items():
        L.append(
            f"| {part} | " + " | ".join(f"{v[k]['cost']:.1f}; {v[k]['harmful_share']:.1%}" for k in POLICIES) + " |"
        )
    L += [
        "",
        "## By candidate source (cost; harmful share)",
        "",
        "| Setting/source | " + " | ".join(NAMES[k] for k in POLICIES) + " |",
    ]
    L.append("|---" * (len(POLICIES) + 1) + "|")
    for key, v in res["by_setting_source"].items():
        L.append(
            f"| {key} | " + " | ".join(f"{v[k]['cost']:.1f}; {v[k]['harmful_share']:.1%}" for k in POLICIES) + " |"
        )
    L += [
        "",
        f"Share of three-tier candidates refused outright: {res['three_tier_refused_share']}.",
        "",
        "## Family T (per-seed means, Wilcoxon, two-sided, Holm)",
        "",
        "| Setting | Metric | Comparison | Predicted | Mean difference per seed | Seeds first lower | Holm p | As predicted |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in res["family_T"]:
        L.append(
            f"| {r['setting']} | {r['metric']} | {r['a']} - {r['b']} | {'higher' if r['predicted_sign'] > 0 else 'lower'} | "
            f"{r['mean_diff_per_seed']:+.4f} | {r['seeds_a_lower']}/{r['n_seeds']} | {r['p_holm']:.3f} | {'yes' if r['as_predicted'] else 'no'} |"
        )
    L += [
        "",
        f"**Declared hypothesis {'supported' if res['supported'] else 'NOT supported'}** (all four as predicted, Holm p < 0.05).",
    ]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="analyse")
    ap.add_argument("--part")
    ap.add_argument("--seeds", type=int, nargs="+")
    a = ap.parse_args()
    cfg = load_params()["amendment20"]
    if a.cmd == "run":
        run(a.part, a.seeds, "runs", [cfg["reject"]])
    elif a.cmd == "design":
        run(a.part, a.seeds or cfg["design_seeds"], "design", cfg["reject_grid"])
    else:
        main()
