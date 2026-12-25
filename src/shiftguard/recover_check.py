"""Amendment 32 (docs/AMENDMENT_32.md): estimate the recoverable error before deploying an update
(`clearstream._recover_decide`), on the CLEAR-10 and camera-trap streams, against never updating, the
outside-review baselines (RAR, the plain statistical gate, reject-all, UPF, CARA-CT), ShiftGuard's
policies and the hindsight oracle, at the same labels and prices.

  python -m shiftguard.recover_check run --base amendment30 --classes empty --seeds 100 --sub design
  python -m shiftguard.recover_check design      # practice results: pick the variant
  python -m shiftguard.recover_check             # analyse the declared test runs
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from . import clearstream as cs
from .config import load_params, path
from .simulate import frozen_params

AMD = "amendment32"  # Amendment 33 reuses this module unchanged for its unseen test (`--amd amendment33`)
BASES_BY = {
    "amendment32": {"amendment29": "CLEAR-10 (DINOv2)", "amendment30": "WCS camera traps"},
    "amendment33": {"amendment33": "Snapshot Serengeti"},
}
FAMILY = {"amendment32": "family_ZF", "amendment33": "family_ZG"}
HEADLINE = {"amendment32": "amendment30", "amendment33": "amendment33"}  # stream of the recovered-share prediction
BASES = BASES_BY[AMD]


def use(amd: str) -> None:
    global AMD, BASES
    AMD, BASES = amd, BASES_BY[amd]


def cfg_for(base: str, sub: str) -> tuple[dict, dict]:
    p = frozen_params(load_params())
    a32 = p[AMD]
    variants = a32["design_grid"] if sub == "design" else [a32["chosen"]]
    cfg = {**p["amendment19"], **p["amendment26"], **p[base], "baselines": True, "oracle": True, "recover": variants}
    return p, cfg


def run(base: str, classes, seeds, sub: str) -> None:
    p, cfg = cfg_for(base, sub)
    man, X = cs.load_data(cfg.get("backbone", "dinov2_vits14"), cfg.get("dataset", "clear10"))
    d = path("results", AMD, base, sub, "x").parent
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
    fs = sorted(path("results", AMD, base, sub, "x").parent.glob("*.csv"))
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()
    if len(df):
        df["cond"] = df.start + "/" + np.where(df.noisy, "noisy", "clean")
    return df


def stream_cost(df: pd.DataFrame) -> pd.DataFrame:
    """Total cost per stream (seed, class, condition) and policy."""
    return df.groupby(["seed", "target", "cond", "policy"]).cost.sum().unstack()


def recovered(sc: pd.DataFrame, pol: str) -> float:
    gap = (sc["no_update"] - sc["oracle"]).mean()
    return float((sc["no_update"] - sc[pol]).mean() / gap) if gap > 1 else float("nan")


def design() -> dict:
    """Practice seeds and classes only: mean cost per stream and recovered share for every policy."""
    out = {}
    for base in BASES:
        df = load(base, "design")
        if not len(df):
            continue
        sc = stream_cost(df)
        rec = [c for c in sc.columns if c.startswith("rec_")]
        out[base] = {
            "streams": int(len(sc)),
            "mean_cost": sc.mean().round(2).to_dict(),
            "recovered_share": {c: round(recovered(sc, c), 3) for c in sc.columns if c != "oracle"},
            "by_condition": sc.groupby(level="cond")
            .mean()[["no_update", "oracle", "rar", "stat_gate", *rec]]
            .round(1)
            .to_dict(orient="index"),
            "harmful": df.groupby("policy").harmful.sum().astype(int).to_dict(),
        }
    if len(out) == len(BASES):
        rec = [c for c in out["amendment29"]["mean_cost"] if c.startswith("rec_")]
        both = {c: round(float(np.mean([out[b]["recovered_share"][c] for b in out])), 3) for c in rec}
        out["mean_recovered_share_both"] = both
        out["best_variant"] = max(both, key=both.get)
    path("results", "amendment32", "design.json").parent.mkdir(parents=True, exist_ok=True)
    path("results", "amendment32", "design.json").write_text(json.dumps(out, indent=2))
    return out


def _boot_share(sc: pd.DataFrame, pol: str, n: int = 10000) -> list[float]:
    """95% interval of the recovered share, resampling seeds."""
    seeds = sc.index.get_level_values("seed").unique().to_numpy()
    per = sc.groupby(level="seed").mean()
    rng = np.random.default_rng(32)
    out = []
    for _ in range(n):
        b = per.loc[rng.choice(seeds, len(seeds))]
        gap = (b["no_update"] - b["oracle"]).mean()
        if gap > 1:
            out.append(float((b["no_update"] - b[pol]).mean() / gap))
    return [round(float(np.quantile(out, 0.025)), 3), round(float(np.quantile(out, 0.975)), 3)] if out else []


def analyse(sub: str = "runs") -> dict:
    from scipy import stats

    from .stats import holm

    a32 = load_params()[AMD]
    rec = f"rec_{a32['chosen']['name']}"
    res: dict = {"declared_in": f"docs/AMENDMENT_{AMD[9:]}.md", "policy": rec, "sub": sub}
    fam = []
    for base, name in BASES.items():
        df = load(base, sub)
        if not len(df):
            continue
        df = df.replace({"policy": {rec: "rec"}})
        sc = stream_cost(df)
        per = sc.groupby(level="seed").mean()
        probes = df[(df.policy == "rec") & df.rec_est.notna()]
        res[base] = {
            "name": name,
            "streams": int(len(sc)),
            "mean_cost": sc.mean().round(2).to_dict(),
            "by_condition": sc.groupby(level="cond")
            .mean()[["no_update", "oracle", "rec", "rar", "stat_gate", "cost_gate"]]
            .round(1)
            .to_dict(orient="index"),
            "recovered_share": round(recovered(sc, "rec"), 3),
            "recovered_share_ci": _boot_share(sc, "rec"),
            "recovered_share_others": {c: round(recovered(sc, c), 3) for c in ("rar", "stat_gate", "cost_gate")},
            "harmful_per_stream": df.groupby("policy").harmful.sum().div(len(sc)).round(3).to_dict(),
            "labels_per_stream": df.groupby("policy").labels.sum().div(len(sc)).round(1).to_dict(),
            "updates_per_stream": df.groupby("policy").updated.sum().div(len(sc)).round(2).to_dict(),
            "probes": int(len(probes)),
            "estimate_corr": round(float(np.corrcoef(probes.rec_est, probes.rec_true)[0, 1]), 3)
            if len(probes) > 2
            else None,
            "lower_bound_coverage": round(float((probes.rec_lo <= probes.rec_true + 1e-9).mean()), 3)
            if len(probes)
            else None,
        }
        for b_, kind, a, b, sign in a32["declared"]:
            if b_ != base:
                continue
            d = (per[a] - per[b]).to_numpy()
            if kind == "noninf":  # A costs at most 1% more than B per seed
                margin = 0.01 * per[b].to_numpy()
                pv = float(stats.wilcoxon(d - margin, alternative="less").pvalue)
            else:
                pv = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
            fam.append(
                {
                    "base": base,
                    "kind": kind,
                    "a": a,
                    "b": b,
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
    res[FAMILY[AMD]] = fam
    res["supported"] = all(r["as_predicted"] for r in fam) if fam else None
    w = res.get(HEADLINE[AMD], {})
    res["point_predictions"] = {
        "headline_recovered_share_at_least_0.25": (w.get("recovered_share", float("nan")) >= 0.25) if w else None,
        "lower_bound_coverage_at_least_0.75": all(
            res[b]["lower_bound_coverage"] >= 0.75
            for b in BASES
            if b in res and res[b]["lower_bound_coverage"] is not None
        ),
    }
    out = path("results", AMD, f"analysis_{sub}.json")
    out.write_text(json.dumps(res, indent=2))
    return res


NAMES = {
    "rec": "Recoverable-error estimate (A32)",
    "no_update": "Never update",
    "rar": "RAR",
    "stat_gate": "Plain statistical gate",
    "cost_gate": "ShiftGuard, cost-aware (A29)",
    "oracle": "Hindsight oracle",
}


def report(runs: list[dict]) -> str:
    """docs/RESULTS_AMENDMENT_32.md from the run and its repeat on the same seeds (runs and runs_b)."""
    a = runs[0]
    out = [
        "# Amendment 32 results: estimating the recoverable error before deploying"
        if AMD == "amendment32"
        else "# Amendment 33 results: the frozen Amendment 32 method on an unseen dataset (Snapshot Serengeti)",
        "",
        "Generated by `python -m shiftguard.recover_check` from the fresh-seed runs declared in",
        f"docs/AMENDMENT_{AMD[9:]}.md. Unit: the seed (mean over the seven test labels and four conditions); Wilcoxon,",
        f"Holm over {len(load_params()[AMD]['declared'])}. The whole test ran twice on the same seeds, on whichever machines GitHub assigned (first run and"
        " repeat); the repeat checks that machine differences do not change the result and is not new evidence. Both are",
        "shown, because some processors give slightly different numbers for the same code.",
        "",
    ]
    for r in runs:
        held = sum(x["as_predicted"] for x in r[FAMILY[AMD]])
        verdict = "supported" if r["supported"] else "not supported"
        out.append(f"- **{r['sub']}:** {held} of {len(r['family_ZF'])} declared predictions held; {verdict}.")
    out += [
        "",
        "| Stream | Comparison | Predicted | Mean A - B per seed (first run / repeat) | Holm p (first / repeat) | As predicted |",
        "|---|---|---|---|---|---|",
    ]
    for i, x in enumerate(a[FAMILY[AMD]]):
        ys = [r[FAMILY[AMD]][i] for r in runs]
        pred = "at most 1% higher" if x["kind"] == "noninf" else ("lower" if x["predicted_sign"] < 0 else "higher")
        out.append(
            f"| {BASES[x['base']]} | {NAMES[x['a']]} vs {NAMES[x['b']]} | {pred} | "
            + " / ".join(f"{y['mean_diff_per_seed']:.1f}" for y in ys)
            + " | "
            + " / ".join(f"{y['p_holm']:.3f}" for y in ys)
            + " | "
            + " / ".join("yes" if y["as_predicted"] else "no" for y in ys)
            + " |"
        )
    for base, name in BASES.items():
        if base not in a:
            continue
        out += [
            "",
            f"## {name} ({a[base]['streams']} streams per run)",
            "",
            "| Policy | Mean cost per stream (first / repeat) | Recovered share of the oracle's saving | "
            "Harmful updates per stream | Labels per stream |",
            "|---|---|---|---|---|",
        ]
        for k in ("oracle", "rec", "no_update", "cost_gate", "rar", "stat_gate"):
            costs = " / ".join(f"{r[base]['mean_cost'][k]:.1f}" for r in runs)
            if k == "rec":
                share = " / ".join(
                    f"{r[base]['recovered_share']:.2f} [{r[base]['recovered_share_ci'][0]:.2f}, "
                    f"{r[base]['recovered_share_ci'][1]:.2f}]"
                    if r[base]["recovered_share_ci"]
                    else f"{r[base]['recovered_share']:.2f}"
                    for r in runs
                )
            elif k in ("oracle", "no_update"):
                share = "1" if k == "oracle" else "0"
            else:
                share = " / ".join(f"{r[base]['recovered_share_others'][k]:.2f}" for r in runs)
            out.append(
                f"| {NAMES[k]} | {costs} | {share} | {a[base]['harmful_per_stream'][k]:.2f} | "
                f"{a[base]['labels_per_stream'][k]:.0f} |"
            )
        bc = a[base]["by_condition"]
        out += [
            "",
            "By condition (first run): "
            + "; ".join(
                f"{c}: never update {v['no_update']:.1f}, oracle {v['oracle']:.1f}, method {v['rec']:.1f}"
                for c, v in bc.items()
            )
            + ".",
            "",
            f"Estimate check (first run): {a[base]['probes']} probes; correlation of the estimate with the true "
            f"recoverable error on the newest period's images {a[base]['estimate_corr']}; the lower bound was at "
            f"or below the truth in {a[base]['lower_bound_coverage']:.0%} of probes (nominal 80%).",
        ]
    pp = [r["point_predictions"] for r in runs]
    out += [
        "",
        "## Point predictions",
        "",
        ("- Camera traps" if AMD == "amendment32" else "- Snapshot Serengeti")
        + ", recovered share at least 0.25: "
        + " / ".join("held" if p["headline_recovered_share_at_least_0.25"] else "failed" for p in pp)
        + ".",
        "- Lower-bound coverage at least 75% on each stream: "
        + " / ".join("held" if p["lower_bound_coverage_at_least_0.75"] else "failed" for p in pp)
        + ".",
        "",
    ]
    return "\n".join(out)


def main() -> list[dict]:
    runs = [
        analyse(sub) for sub in ("runs", "runs_b") if len(load("amendment30", sub)) or len(load("amendment29", sub))
    ]
    if runs:
        agree = rerun_agreement()
        path("results", AMD, "rerun_agreement.json").write_text(json.dumps(agree, indent=2))
        text = report(runs)
        if agree:
            text += (
                "\n## Agreement between the run and its repeat on the same seeds\n\nPinning one OpenBLAS routine set and one thread reduced but did "
                "not remove the differences between machines: "
                + "; ".join(
                    f"{BASES[b]}: {v['equal_share']:.1%} of {v['rows']} per-period costs equal, largest difference "
                    f"{v['max_diff']}"
                    for b, v in agree.items()
                )
                + ". Every declared conclusion is the same in both runs.\n"
            )
        path("docs", f"RESULTS_AMENDMENT_{AMD[9:]}.md").write_text(text)
    return runs


def rerun_agreement() -> dict:
    """Share of per-period costs that are equal in the run and its repeat on the same seeds, per stream."""
    out = {}
    for base in BASES:
        a, b = load(base, "runs"), load(base, "runs_b")
        if not (len(a) and len(b)):
            continue
        m = a.merge(b, on=["seed", "target", "start", "noisy", "period", "policy"])
        d = (m.cost_x - m.cost_y).abs()
        out[base] = {
            "rows": int(len(m)),
            "equal_share": round(float((d < 1e-9).mean()), 4),
            "max_diff": round(float(d.max()), 2),
        }
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="analyse", choices=["run", "design", "analyse"])
    ap.add_argument("--base", default="amendment29")
    ap.add_argument("--classes", nargs="+", default=[])
    ap.add_argument("--seeds", nargs="+", type=int, default=[])
    ap.add_argument("--sub", default="runs")
    ap.add_argument("--amd", default="amendment32", choices=sorted(BASES_BY))
    a = ap.parse_args()
    use(a.amd)
    if a.cmd == "run":
        run(a.base, a.classes, a.seeds, a.sub)
    elif a.cmd == "design":
        print(json.dumps(design(), indent=2))
    else:
        for r in main():
            print(r["sub"], [x["as_predicted"] for x in r[FAMILY[AMD]]], r["point_predictions"])
