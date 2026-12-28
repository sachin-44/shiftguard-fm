"""Amendment 34 (docs/AMENDMENT_34.md): the priced buy rule with a guarantee over the whole stream
(`clearstream._buy_decide`) on CLEAR-10, the WCS camera traps and Snapshot Serengeti, against DISCERN and
ease.ml/ci as promotion gates, the frozen Amendment 32 rule, never updating, RAR, UPF, CARA-CT, the plain
statistical gate, ShiftGuard's price-checked rule and the hindsight oracle, at the same labels and prices.

  python -m shiftguard.buy_check run --base amendment29 --classes baseball --seeds 100 --sub design
  python -m shiftguard.buy_check design      # practice results: pick the variant
  python -m shiftguard.buy_check             # analyse the declared test runs
"""

from __future__ import annotations

import argparse
import json
import re

import numpy as np
import pandas as pd

from . import clearstream as cs
from .config import load_params, path
from .recover_check import _boot_share, recovered, stream_cost
from .simulate import frozen_params

AMD = "amendment34"
BASES = {"amendment29": "CLEAR-10 (DINOv2)", "amendment30": "WCS camera traps", "amendment33": "Snapshot Serengeti"}
PRACTICE = ("amendment29", "amendment30")
# Amendment 35 (docs/AMENDMENT_35.md): the frozen Amendment 34 rule on the inspection datasets' real conditions
INSPECT = {
    "a35_m2ad_light": "M2AD, ten illuminations",
    "a35_m2ad_view": "M2AD, twelve camera views",
    "a35_realiad": "Real-IAD, five cameras",
    "a35_realiad_new": "Real-IAD, ten untouched categories",
}
INSPECT_SOURCES = (
    "m2ad_light",
    "m2ad_view",
    "realiad",
    "acs",
)
OPEN = {
    "a40_acs": "US census survey (California), 2014-2023",
    "a40_arxiv": "arXiv papers, 2015-2024",
}  # Serengeti has no practice labels: its seven labels are test labels


def variants(sub: str) -> list[dict]:
    P = load_params()
    a = P[AMD]
    if sub.endswith(("39", "42", "43")):  # Amendments 39, 42, 43; Amendment 34's chosen rule kept beside them
        b = P[{"39": "amendment39", "42": "amendment42", "43": "amendment43"}[sub[-2:]]]
        own = b["design_grid"] if sub.startswith("design") else [b["chosen"]]
        return own + [a["chosen"]] + a["others"]
    own = a["design_grid"] if sub == "design" else [a["chosen"]]
    return own + a["others"]


def cfg_for(base: str, sub: str) -> tuple[dict, dict]:
    if sub.startswith("killv"):  # idea search round 4, kill test V: the same checks with and without reuse
        p, cfg = cfg_for(base, "design45_lag1")
        rule, dis = p["amendment46"]["ours"], p["amendment46"]["discern"]
        cfg["recover"] = [
            rule,
            {**rule, "name": rule["name"] + "_noreuse", "reuse": False},
            dis,
            {**dis, "name": dis["name"] + "_noreuse", "reuse": False},
        ]
        return p, cfg
    if "48" in sub:  # Amendment 48: Amendment 45's lag-1 runs with the second head (one hidden layer)
        p, cfg = cfg_for(base, sub.replace("48", "45_lag1"))
        p["model"] = {**p["model"], "head": p["amendment48"]["head"]}
        return p, cfg
    p = frozen_params(load_params())
    cfg = {**p["amendment19"], **p["amendment26"], **p[base], "baselines": True, "oracle": True}
    cfg["recover"] = variants(sub)
    if base in INSPECT:  # Amendment 35: the frozen chosen rule, misses priced, plus its symmetric ablation
        a35 = p["amendment35"]
        cfg.update(miss_weight=a35["miss_weight"], fa_weight=a35["fa_weight"])
        cfg["recover"] = (
            variants(sub) + a35["others"]
            if sub.endswith("42")
            else variants("runs") + a35["others"] + [p["amendment39"]["chosen"]]
        )
    if "45_lag" in sub:  # idea search, kill test T: check on the period that will be served
        a43 = p["amendment43"]
        if base in INSPECT or sub.startswith("design"):  # misses priced on inspection and on practice data
            cfg.update(miss_weight=a43["miss_weight"], fa_weight=a43["fa_weight"])
        cfg["recover"] = [a43["chosen"], p[AMD]["chosen"]] + p["amendment41"]["others"]
        cfg["pool_lag"] = int(re.search(r"_lag(\d)", sub).group(1))
        cfg["l_diag"] = sub.endswith("_ldiag")  # idea search, kill test L (diagnostic columns only)
        cfg["w_diag"] = sub.endswith("_wdiag")  # idea search round 4, kill test W (diagnostic columns only)
        cfg["k_diag"] = sub.endswith("_kdiag")  # idea search round 4, kill test K (diagnostic columns only)
        return p, cfg
    if "47" in sub and sub.startswith(("design47", "runs47")):  # Amendment 47: the base rule and its variants
        a47 = p["amendment47"]
        cfg.update(miss_weight=a47["miss_weight"], fa_weight=a47["fa_weight"])
        cfg["recover"] = [a47["base"]] + (a47["design_grid"] if sub.startswith("design") else [a47["chosen"]])
        return p, cfg
    if "runs46" in sub:  # Amendment 46: the two checks the system picks between, a label's price from the sub
        a46 = p["amendment46"]
        cfg.update(miss_weight=a46["miss_weight"], fa_weight=a46["fa_weight"])
        cfg["recover"] = [a46["ours"], a46["discern"]]
        p["costs"] = {**p["costs"], "verified_label": float(sub.split("_p", 1)[1])}
        return p, cfg
    if "44" in sub:  # Amendment 44: misses priced, a label's price from the sub ("runs44_p3" = 3)
        a44 = p["amendment44"]
        cfg.update(miss_weight=a44["miss_weight"], fa_weight=a44["fa_weight"])
        b = a44["design_grid"] if sub.startswith("design") else [a44["chosen"]]
        cfg["recover"] = b + [p["amendment43"]["chosen"]] + a44["others"]
        if "_p" in sub:
            p["costs"] = {**p["costs"], "verified_label": float(sub.split("_p", 1)[1])}
    if sub.endswith("43"):  # Amendment 43: misses priced everywhere, price-aware DISCERN and ease.ml/ci beside
        a43 = p["amendment43"]
        cfg.update(miss_weight=a43["miss_weight"], fa_weight=a43["fa_weight"])
        cfg["recover"] = variants(sub) + p["amendment41"]["others"]
    if sub.startswith("a41"):  # Amendment 41: DISCERN and ease.ml/ci told the prices too; a price sweep
        a41 = p["amendment41"]
        cfg["recover"] = cfg["recover"] + a41["others"]
        if "_w" in sub:
            cfg["miss_weight"] = float(sub.split("_w", 1)[1])
    if base in OPEN:  # Amendment 40: both rules (Amendments 34 and 39) on the open non-image streams
        cfg["recover"] = variants(sub) if sub.endswith("42") else variants("runs") + [p["amendment39"]["chosen"]]
    return p, cfg


def sens_cell(p: dict, cfg: dict, cell: str) -> None:
    """Amendment 37: change one setting from the declared defaults (params amendment37 cells)."""
    ch = load_params()["amendment37"]["cells"][cell]
    for k, v in ch.items():
        if k in ("harmful_update", "verified_label"):
            p["costs"] = {**p["costs"], k: v}
        elif k in ("s", "k"):
            cfg["recover"] = [{**r, k: v} if r.get("kind") == "buy" else r for r in cfg["recover"]]
        else:
            cfg[k] = v


def run(base: str, classes, seeds, sub: str) -> None:
    p, cfg = cfg_for(base, "runs" if sub.startswith("sens_") else sub)
    if sub.startswith("sens_"):
        sens_cell(p, cfg, sub[5:])
        cfg["recover"] = cfg["recover"] + p["amendment41"]["others"]  # the price-told gates beside them
    inspect = cfg.get("dataset") in INSPECT_SOURCES
    if not inspect:
        man, X = cs.load_data(cfg.get("backbone", "dinov2_vits14"), cfg.get("dataset", "clear10"))
    d = path("results", AMD, base, sub, "x").parent
    d.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        for target in classes:
            if inspect and cfg["dataset"] == "acs":  # Amendment 40: one stream per question, target "yes"
                from .opendata import acs_table

                man, X = acs_table(target)
            elif inspect:  # Amendment 35: one stream per product category, target "defect"
                from .inspect_stream import category_table

                man, X = category_table(cfg["dataset"], target)
            rows = []
            for start in cfg["starts"]:
                for noisy in (False, True):
                    pos = "yes" if cfg.get("dataset") == "acs" else "defect"
                    rows += cs.unit(p, man, X, pos if inspect else target, seed, noisy, cfg, start)
                    print(seed, target, start, noisy, flush=True)
            out = pd.DataFrame(rows)
            if inspect:
                out["target"] = target
            out.to_csv(d / f"{target}_{seed}.csv", index=False)


def load(base: str, sub: str, amd: str = AMD) -> pd.DataFrame:
    fs = sorted(path("results", amd, base, sub, "x").parent.glob("*.csv"))
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()
    if len(df):
        df["cond"] = df.start + "/" + np.where(df.noisy, "noisy", "clean")
        if "target" not in df:
            df["target"] = "all"
    return df


def design42(amd: str = "amendment42", sub: str = "design42", incumbent: str | None = None) -> dict:
    """Amendment 42's choice on practice data (docs/AMENDMENT_42.md): highest recovered share averaged over
    CLEAR-10 and the camera traps among its three variants and Amendment 34's chosen rule; ties go to the
    candidate that buys fewer labels."""
    P = load_params()
    cands = [incumbent or P[AMD]["chosen"]["name"]] + [v["name"] for v in P[amd]["design_grid"]]
    out: dict = {}
    for base in PRACTICE:
        df = load(base, sub)
        if not len(df):
            return {"missing": base}
        sc = stream_cost(df)
        out[base] = {
            "streams": int(len(sc)),
            "mean_cost": sc.mean().round(2).to_dict(),
            "recovered_share": {c: round(recovered(sc, f"rec_{c}"), 3) for c in cands},
            "labels_per_stream": {
                c: round(float(df[df.policy == f"rec_{c}"].labels.sum() / len(sc)), 1) for c in cands
            },
            "harmful_per_stream": df.groupby("policy").harmful.sum().div(len(sc)).round(3).to_dict(),
        }
    both = {c: round(float(np.mean([out[b]["recovered_share"][c] for b in PRACTICE])), 3) for c in cands}
    labels = {c: float(np.mean([out[b]["labels_per_stream"][c] for b in PRACTICE])) for c in cands}
    out["mean_recovered_share_both"] = both
    out["chosen"] = max(cands, key=lambda c: (both[c], -labels[c]))
    path("results", amd, "design.json").parent.mkdir(parents=True, exist_ok=True)
    path("results", amd, "design.json").write_text(json.dumps(out, indent=2))
    return out


def design() -> dict:
    """Practice seeds and labels only (CLEAR-10 and the camera traps): every policy's mean cost and
    recovered share; the variant with the highest recovered share averaged over the two streams wins
    (ties: the smaller label cap), the rule fixed in docs/AMENDMENT_34.md before any practice run."""
    out = {}
    grid = [v["name"] for v in load_params()[AMD]["design_grid"]]
    for base in PRACTICE:
        df = load(base, "design")
        if not len(df):
            continue
        sc = stream_cost(df)
        out[base] = {
            "streams": int(len(sc)),
            "mean_cost": sc.mean().round(2).to_dict(),
            "recovered_share": {c: round(recovered(sc, c), 3) for c in sc.columns if c != "oracle"},
            "harmful_per_stream": df.groupby("policy").harmful.sum().div(len(sc)).round(3).to_dict(),
            "labels_per_stream": df.groupby("policy").labels.sum().div(len(sc)).round(1).to_dict(),
            "by_condition": sc.groupby(level="cond").mean().round(1).to_dict(orient="index"),
        }
    if all(b in out for b in PRACTICE):
        both = {g: round(float(np.mean([out[b]["recovered_share"][f"rec_{g}"] for b in PRACTICE])), 3) for g in grid}
        out["mean_recovered_share_both"] = both
        out["best_variant"] = max(grid, key=lambda g: (both[g], -grid.index(g)))
    path("results", AMD, "design.json").parent.mkdir(parents=True, exist_ok=True)
    path("results", AMD, "design.json").write_text(json.dumps(out, indent=2))
    return out


SHORT = {"a32": "a32", "discern": "discern", "easeml": "easeml"}


STUDIES = {  # amendment: (results folder, streams, declared predictions, family name)
    "amendment34": ("amendment34", BASES, ("amendment34", "declared"), "family_ZH"),
    "amendment35": ("amendment34", INSPECT, ("amendment35_declared",), "family_ZI"),
    "amendment36": ("amendment36", BASES, ("amendment36", "declared"), "family_ZJ"),
    "amendment38": (
        "amendment34",
        {"binary": "CLEAR-10, CLIP, one class at a time", "manyclass": "CLEAR-10, CLIP, every class"},
        ("amendment38", "declared"),
        "family_ZK",
    ),
    "amendment42": (
        "amendment34",
        {
            "amendment29": "CLEAR-10 (DINOv2)",
            "clip_binary": "CLEAR-10, CLIP, one class at a time",
            "clip_many": "CLEAR-10, CLIP, every class",
            "arxiv_many": "arXiv papers, every label",
            "amendment30": "WCS camera traps",
            "amendment33": "Snapshot Serengeti",
            "a35_realiad": "Real-IAD, five cameras",
        },
        ("amendment42", "declared"),
        "family_ZN",
    ),
    "amendment43": ("amendment34", INSPECT, ("amendment43", "declared"), "family_ZO"),
    "amendment44": ("amendment34", INSPECT, ("amendment44", "declared"), "family_ZP"),
    "amendment41": ("amendment34", INSPECT, ("amendment41", "declared"), "family_ZM"),
    "amendment39": (
        "amendment34",
        {**INSPECT, **OPEN, "a40_arxiv_many": "arXiv papers, every label"},
        ("amendment39", "declared"),
        "family_ZL",
    ),
}


def analyse(sub: str = "runs", study: str = "amendment34") -> dict:
    from scipy import stats

    from .stats import holm

    folder, bases, dkey, family = STUDIES[study]
    P = load_params()
    a = P[AMD]
    declared = P[dkey[0]] if len(dkey) == 1 else P[dkey[0]][dkey[1]]
    ren = {f"rec_{a['chosen']['name']}": "buy", **{f"rec_{v['name']}": v["name"] for v in a["others"]}}
    ren.update({f"rec_{v['name']}": v["name"] for v in P["amendment35"]["others"]})
    c39 = P["amendment39"]["chosen"]["name"]
    ren.update({f"rec_{c39}": "buy2", f"buy_{c39}": "buy2"})
    ren.update({f"rec_{v['name']}": v["name"] for v in P["amendment41"]["others"]})
    c44 = P.get("amendment44", {}).get("chosen")
    if c44 and c44["name"] != P["amendment43"]["chosen"]["name"]:
        ren.update({f"rec_{c44['name']}": "buy5"})
    c43 = P["amendment43"].get("chosen")
    if c43 and c43["name"] != a["chosen"]["name"]:
        ren.update({f"rec_{c43['name']}": "buy4"})
    c42 = P["amendment42"].get("chosen")
    if c42 and c42["name"] != a["chosen"]["name"]:
        ren.update({f"rec_{c42['name']}": "buy3", f"buy_{c42['name']}": "buy3"})
    res: dict = {"declared_in": f"docs/AMENDMENT_{study[9:]}.md", "sub": sub}
    fam = []
    for base, name in bases.items():
        src = {
            "a40_arxiv_many": ("a40_arxiv", sub + "39", "amendment36"),
            "binary": ("amendment28", sub, "amendment34"),
            "manyclass": ("amendment28", sub, "amendment36"),
            "clip_binary": ("amendment28", sub, "amendment34"),
            "clip_many": ("amendment28", sub, "amendment36"),
            "arxiv_many": ("a40_arxiv", sub, "amendment36"),
        }.get(base, (base, sub, folder))
        df = load(*src)
        if not len(df):
            continue
        df = df.replace({"policy": ren})
        sc = stream_cost(df)
        per = sc.groupby(level="seed").mean()
        probes = df[(df.policy == "buy") & df.rec_lo.notna()]
        deploys = df[(df.policy == "buy") & df.updated]
        res[base] = {
            "name": name,
            "streams": int(len(sc)),
            "mean_cost": sc.mean().round(2).to_dict(),
            "by_condition": sc.groupby(level="cond").mean().round(1).to_dict(orient="index"),
            "recovered_share": round(recovered(sc, "buy"), 3),
            "recovered_share_ci": _boot_share(sc, "buy"),
            "recovered_share_all": {c: round(recovered(sc, c), 3) for c in sc.columns if c != "oracle"},
            "harmful_per_stream": df.groupby("policy").harmful.sum().div(len(sc)).round(3).to_dict(),
            "streams_with_harm": df.groupby(["seed", "target", "cond", "policy"])
            .harmful.any()
            .groupby(level="policy")
            .mean()
            .round(3)
            .to_dict(),
            "labels_per_stream": df.groupby("policy").labels.sum().div(len(sc)).round(1).to_dict(),
            "updates_per_stream": df.groupby("policy").updated.sum().div(len(sc)).round(2).to_dict(),
            "probes": int(len(probes)),
            "lower_bound_coverage": round(float((probes.rec_lo <= probes.rec_true + 1e-9).mean()), 4)
            if len(probes)
            else None,
            # the guarantee's event: a deployment whose true gain on the newest period's pool is below zero
            "deploys": int(len(deploys)),
            "deploys_negative_pool_gain": int((deploys.rec_true < 0).sum()),
            "streams_with_negative_pool_gain_deploy": round(
                float(
                    (deploys.rec_true < 0).groupby([deploys.seed, deploys.target, deploys.cond]).any().sum() / len(sc)
                ),
                4,
            ),
        }
        for b_, kind, x, y_, sign in declared:
            if b_ != base:
                continue
            d = (per[x] - per[y_]).to_numpy()
            if kind == "noninf":
                pv = float(stats.wilcoxon(d - 0.01 * per[y_].to_numpy(), alternative="less").pvalue)
            else:
                pv = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
            fam.append(
                {
                    "base": base,
                    "kind": kind,
                    "a": x,
                    "b": y_,
                    "predicted_sign": sign,
                    "mean_diff_per_seed": round(float(d.mean()), 3),
                    "seeds_a_higher": int((d > 0).sum()),
                    "n_seeds": len(d),
                    "p_value": pv,
                }
            )
    for r, pa in zip(fam, holm([r["p_value"] for r in fam]), strict=True):
        r["p_holm"] = pa
        ok = (
            pa < 0.05
            if r["kind"] == "noninf"
            else pa < 0.05 and np.sign(r["mean_diff_per_seed"]) == r["predicted_sign"]
        )
        r["as_predicted"] = bool(ok)
    res[family] = fam
    res["supported"] = all(r["as_predicted"] for r in fam) if fam else None
    pts = a.get("point", {})
    res["point_predictions"] = {
        "recovered_share_at_least": {
            b: res[b]["recovered_share"] >= pts.get("recovered_share", 0.25) for b in bases if b in res
        },
        "streams_with_negative_pool_gain_deploy_at_most_delta": {
            b: res[b]["streams_with_negative_pool_gain_deploy"] <= float(a["chosen"]["delta"])
            for b in bases
            if b in res
        },
    }
    path("results", study, f"analysis_{sub}.json").parent.mkdir(parents=True, exist_ok=True)
    path("results", study, f"analysis_{sub}.json").write_text(json.dumps(res, indent=2))
    return res


def analyse45() -> dict:
    """Amendment 45 (docs/AMENDMENT_45.md): checking on the served period (lag 0) against the previous
    period (lag 1), every policy alike; unit = one category on one seed; Wilcoxon, Holm (family ZQ)."""
    from scipy import stats

    from .stats import holm

    a = load_params()["amendment45"]
    res: dict = {"declared_in": "docs/AMENDMENT_45.md"}
    unit: dict = {}
    for base in a["seeds"]:
        for lag in (0, 1):
            df = load(base, f"runs45_lag{lag}")
            if not len(df):
                continue
            sc = stream_cost(df)
            unit[(base, lag)] = sc.groupby(level=["seed", "target"]).mean()
            res[f"{base}@lag{lag}"] = {
                "streams": int(len(sc)),
                "mean_cost": sc.mean().round(1).to_dict(),
                "harmful_per_stream": df.groupby("policy").harmful.sum().div(len(sc)).round(3).to_dict(),
                "labels_per_stream": df.groupby("policy").labels.sum().div(len(sc)).round(1).to_dict(),
            }
    fam = []
    for base, pol, kind in a["declared"]:
        if (base, 0) not in unit or (base, 1) not in unit:
            continue
        x0, x1 = unit[(base, 0)][pol], unit[(base, 1)][pol]
        idx = x0.index.intersection(x1.index)
        d = (x0.loc[idx] - x1.loc[idx]).to_numpy()
        if kind == "noninf":
            pv = float(stats.wilcoxon(d - 0.02 * x1.loc[idx].to_numpy(), alternative="less").pvalue)
        else:
            pv = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
        fam.append(
            {
                "base": base,
                "policy": pol,
                "kind": kind,
                "mean_diff_lag0_minus_lag1": round(float(d.mean()), 2),
                "units_lag0_dearer": int((d > 0).sum()),
                "n_units": len(d),
                "p_value": pv,
            }
        )
    for r, pa in zip(fam, holm([r["p_value"] for r in fam]), strict=True):
        r["p_holm"] = pa
        r["as_predicted"] = bool(pa < 0.05 and (r["kind"] == "noninf" or r["mean_diff_lag0_minus_lag1"] < 0))
    res["family_ZQ"] = fam
    res["supported"] = all(r["as_predicted"] for r in fam) if fam else None
    path("results", "amendment45", "analysis.json").parent.mkdir(parents=True, exist_ok=True)
    path("results", "amendment45", "analysis.json").write_text(json.dumps(res, indent=2))
    return res


def analyse48() -> dict:
    """Amendment 48 (docs/AMENDMENT_48.md): Amendment 45's lag-1 comparison with a second head type
    (one hidden layer); unit = one category on one seed; Wilcoxon, Holm (family ZS)."""
    from scipy import stats

    from .stats import holm

    a = load_params()["amendment48"]
    res: dict = {"declared_in": "docs/AMENDMENT_48.md", "head": a["head"]}
    unit: dict = {}
    for base in a["seeds"]:
        df = load(base, "runs48")
        if not len(df):
            continue
        sc = stream_cost(df)
        unit[base] = sc.groupby(level=["seed", "target"]).mean()
        m = sc.mean()
        gap = m["no_update"] - m["oracle"]
        res[base] = {
            "streams": int(len(sc)),
            "mean_cost": m.round(1).to_dict(),
            "recovered_share": {k: round(float((m["no_update"] - v) / gap), 3) for k, v in m.items()} if gap else {},
            "harmful_per_stream": df.groupby("policy").harmful.sum().div(len(sc)).round(3).to_dict(),
            "labels_per_stream": df.groupby("policy").labels.sum().div(len(sc)).round(1).to_dict(),
        }
    fam = []
    for base, pa, pb, kind in a["declared"]:
        if base not in unit:
            continue
        xa, xb = unit[base][pa], unit[base][pb]
        d = (xa - xb).to_numpy()
        if kind == "noninf":  # a at most 2% dearer than b
            pv = float(stats.wilcoxon(d - 0.02 * xb.to_numpy(), alternative="less").pvalue)
        else:  # a cheaper than b
            pv = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
        fam.append(
            {
                "base": base,
                "a": pa,
                "b": pb,
                "kind": kind,
                "mean_diff": round(float(d.mean()), 2),
                "units_a_dearer": int((d > 0).sum()),
                "n_units": len(d),
                "p_value": pv,
            }
        )
    for r, ph in zip(fam, holm([r["p_value"] for r in fam]), strict=True):
        r["p_holm"] = ph
        r["as_predicted"] = bool(ph < 0.05 and (r["kind"] == "noninf" or r["mean_diff"] < 0))
    res["family_ZS"] = fam
    res["supported"] = all(r["as_predicted"] for r in fam) if len(fam) == len(a["declared"]) else None
    path("results", "amendment48", "analysis.json").parent.mkdir(parents=True, exist_ok=True)
    path("results", "amendment48", "analysis.json").write_text(json.dumps(res, indent=2))
    return res


def design47() -> dict:
    """Amendment 47's choice on practice data (docs/AMENDMENT_47.md): variants within 1% of the base rule's
    cost (ratio averaged over the practice worlds); of those, the fewest harmful updates per stream."""
    a = load_params()["amendment47"]
    base = a["base"]["name"]
    cands = [base] + [v["name"] for v in a["design_grid"]]
    out: dict = {}
    for w in a["practice"]:
        df = load(w, "design47")
        if not len(df):
            return {"missing": w}
        sc = stream_cost(df)
        n = len(sc)
        out[w] = {
            "streams": n,
            "mean_cost": {c: round(float(sc[f"rec_{c}"].mean()), 2) for c in cands},
            "harmful_per_stream": {c: round(float(df[df.policy == f"rec_{c}"].harmful.sum() / n), 4) for c in cands},
            "labels_per_stream": {c: round(float(df[df.policy == f"rec_{c}"].labels.sum() / n), 1) for c in cands},
        }
    ratio = {
        c: float(np.mean([out[w]["mean_cost"][c] / out[w]["mean_cost"][base] for w in a["practice"]])) for c in cands
    }
    harm = {c: float(np.mean([out[w]["harmful_per_stream"][c] for w in a["practice"]])) for c in cands}
    ok = [c for c in cands if ratio[c] <= 1.01]
    out["cost_ratio"] = {c: round(r, 4) for c, r in ratio.items()}
    out["harmful_mean"] = {c: round(h, 4) for c, h in harm.items()}
    out["chosen"] = min(ok, key=lambda c: (harm[c], ratio[c]))
    path("results", "amendment47", "design.json").parent.mkdir(parents=True, exist_ok=True)
    path("results", "amendment47", "design.json").write_text(json.dumps(out, indent=2))
    return out


def analyse46() -> dict:
    """Amendment 46 (docs/AMENDMENT_46.md): the price-picked check against each check alone; unit = one
    category on one seed, its cost summed over the three label prices; Wilcoxon, Holm (family ZR)."""
    from scipy import stats

    from .stats import holm

    a = load_params()["amendment46"]
    ours, dis = f"rec_{a['ours']['name']}", f"rec_{a['discern']['name']}"
    res: dict = {"declared_in": "docs/AMENDMENT_46.md", "tau": a["tau"]}
    unit: dict = {}
    for base in a["seeds"]:
        parts = []
        for price in a["prices"]:
            df = load(base, f"runs46_p{price}")
            if not len(df):
                continue
            sc = stream_cost(df)
            u = sc.groupby(level=["seed", "target"]).mean()[[ours, dis, "no_update", "oracle"]]
            u["auto"] = u[ours] if price >= a["tau"] else u[dis]
            res[f"{base}@{price}"] = {"streams": int(len(sc)), **u.mean().round(1).to_dict()}
            parts.append(u)
        if len(parts) == len(a["prices"]):
            tot = sum(parts)
            unit[base] = tot.rename(columns={ours: a["ours"]["name"], dis: a["discern"]["name"]})
            res[f"{base}@sum"] = unit[base].mean().round(1).to_dict()
    fam = []
    for base, x, y_ in a["declared"]:
        if base not in unit:
            continue
        d = (unit[base][x] - unit[base][y_]).to_numpy()
        pv = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
        fam.append(
            {
                "base": base,
                "a": x,
                "b": y_,
                "mean_diff": round(float(d.mean()), 1),
                "units_a_dearer": int((d > 0).sum()),
                "n_units": int(len(d)),
                "p_value": pv,
            }
        )
    if fam:
        ph = holm([f["p_value"] for f in fam])
        for f, q in zip(fam, ph, strict=True):
            f["p_holm"] = float(q)
            f["as_predicted"] = bool(f["mean_diff"] < 0 and q < 0.05)
    res["family_ZR"] = fam
    res["supported"] = bool(len(fam) == len(a["declared"]) and all(f["as_predicted"] for f in fam))
    out = path("results", "amendment46", "analysis.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    return res


def analyse44() -> dict:
    """Amendment 44 (docs/AMENDMENT_44.md): family ZP over label prices; Wilcoxon over seeds, Holm."""
    from scipy import stats

    from .stats import holm

    P = load_params()
    a = P["amendment44"]
    chosen = a.get("chosen", P["amendment43"]["chosen"])["name"]
    ren = {f"rec_{chosen}": "buy5", **{f"rec_{v['name']}": v["name"] for v in a["others"]}}
    ren[f"rec_{P['amendment43']['chosen']['name']}"] = ren.get(f"rec_{P['amendment43']['chosen']['name']}", "buy4")
    res: dict = {"declared_in": "docs/AMENDMENT_44.md", "chosen": chosen}
    per: dict = {}
    for base in a["seeds"]:
        for price in a["prices"]:
            df = load(base, f"runs44_p{price}")
            if not len(df):
                continue
            df = df.replace({"policy": ren})
            sc = stream_cost(df)
            pseed = sc.groupby(level=["seed", "target"]).mean()  # one unit: a category on one seed
            d = [c for c in ("discern_w", "discern_small_w") if c in sc]
            best = min(d, key=lambda c: sc[c].mean())
            pseed["discern_best"] = pseed[best]
            per[(base, price)] = pseed
            res[f"{base}@{price}"] = {
                "streams": int(len(sc)),
                "mean_cost": sc.mean().round(1).to_dict(),
                "discern_best_is": best,
                "labels_per_stream": df.groupby("policy").labels.sum().div(len(sc)).round(1).to_dict(),
                "harmful_per_stream": df.groupby("policy").harmful.sum().div(len(sc)).round(3).to_dict(),
                "recovered_share_all": {c: round(recovered(sc, c), 3) for c in sc.columns if c != "oracle"},
            }
    fam = []
    for base, price, x, y_, sign in a["declared"]:
        if (base, float(price)) not in per and (base, price) not in per:
            continue
        t = per.get((base, price), per.get((base, float(price))))
        dd = (t[x] - t[y_]).to_numpy()
        pv = float(stats.wilcoxon(dd).pvalue) if np.any(dd != 0) else 1.0
        fam.append(
            {
                "base": base,
                "price": price,
                "a": x,
                "b": y_,
                "predicted_sign": sign,
                "mean_diff_per_unit": round(float(dd.mean()), 2),
                "units_a_higher": int((dd > 0).sum()),
                "n_units": len(dd),
                "p_value": pv,
            }
        )
    for r, pa in zip(fam, holm([r["p_value"] for r in fam]), strict=True):
        r["p_holm"] = pa
        r["as_predicted"] = bool(pa < 0.05 and np.sign(r["mean_diff_per_unit"]) == r["predicted_sign"])
    res["family_ZP"] = fam
    res["supported"] = all(r["as_predicted"] for r in fam) if fam else None
    path("results", "amendment44", "analysis.json").parent.mkdir(parents=True, exist_ok=True)
    path("results", "amendment44", "analysis.json").write_text(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="analyse", choices=["run", "design", "analyse", "analyse48"])
    ap.add_argument("--base", default="amendment29")
    ap.add_argument("--classes", nargs="+", default=[])
    ap.add_argument("--seeds", nargs="+", type=int, default=[])
    ap.add_argument("--sub", default="runs")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.base, a.classes, a.seeds, a.sub)
    elif a.cmd == "design":
        print(json.dumps(design(), indent=2))
    elif a.cmd == "analyse48":
        print(json.dumps(analyse48()["family_ZS"], indent=2))
    else:
        for study, (folder, bases, _, family) in STUDIES.items():
            for sub in ("runs", "runs_b"):
                if any(len(load(b, sub, folder)) for b in bases):
                    r = analyse(sub, study)
                    print(study, sub, [x["as_predicted"] for x in r[family]], r["point_predictions"])
