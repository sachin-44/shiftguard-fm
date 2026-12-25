"""Exploratory positive control requested by an outside review (not pre-registered): how much could any
updating policy save over never updating on the two long real streams, and how much of that saving does
each policy recover?

The hindsight oracle (`clearstream._oracle_rows`) sees every period's test images and picks, by exhaustive
search, the sequence of buy-and-deploy or keep choices with the lowest total declared cost. It buys the
same labels as every other policy and pays the same prices. It is restricted to buy-and-deploy or keep, so
the true optimum could only be lower; on the other hand it uses future test images no policy can see.

Recovered share: eta = (C_no_update - C_policy) / (C_no_update - C_oracle), per stream group, reported only
where the oracle's possible saving is material.

  python -m shiftguard.oracle_check run --amendment amendment30 --classes "equus quagga" --seeds 3200
  python -m shiftguard.oracle_check                    # analyse every amendment with results
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from . import clearstream as cs
from .config import load_params, path
from .simulate import frozen_params

AMENDMENTS = {
    "amendment29": "CLEAR-10 (DINOv2), Amendment 29 streams",
    "amendment30": "WCS camera traps, Amendment 30 streams",
}


def run(amendment: str, classes, seeds) -> None:
    p = frozen_params(load_params())
    cfg = {**p["amendment19"], **p["amendment26"], **p[amendment], "oracle": True}
    man, X = cs.load_data(cfg.get("backbone", "dinov2_vits14"), cfg.get("dataset", "clear10"))
    d = path("results", "oracle", amendment, "x").parent
    d.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        for target in classes:
            rows = []
            for start in cfg["starts"]:
                for noisy in (False, True):
                    rows += cs.unit(p, man, X, target, seed, noisy, cfg, start)
                    print(seed, target, start, noisy, flush=True)
            pd.DataFrame(rows).to_csv(d / f"{target}_{seed}.csv", index=False)


def _boot(x: np.ndarray, rng, n: int = 10000) -> list[float]:
    m = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return [round(float(np.quantile(m, 0.025)), 2), round(float(np.quantile(m, 0.975)), 2)]


def analyse() -> dict:
    rng = np.random.default_rng(4242)
    res: dict = {"note": "exploratory, not pre-registered; hindsight oracle as positive control"}
    for amd, name in AMENDMENTS.items():
        fs = sorted(path("results", "oracle", amd, "x").parent.glob("*.csv"))
        if not fs:
            continue
        df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
        df["cond"] = df.start + "/" + np.where(df.noisy, "noisy", "clean")
        # reproduction check against the committed pre-registered rows
        ref = cs.load("runs", amd)
        key = ["seed", "target", "start", "noisy", "period", "policy"]
        m = df[df.policy != "oracle"].merge(ref, on=key, suffixes=("", "_ref"))
        repro = {
            "rows_compared": int(len(m)),
            "cost_equal_share": round(float(np.mean(np.isclose(m.cost, m.cost_ref, atol=0.011))), 4),
            "max_abs_cost_diff": round(float((m.cost - m.cost_ref).abs().max()), 2),
        }
        per = df.groupby(["seed", "target", "cond", "policy"]).cost.sum().unstack("policy")
        out = {"name": name, "reproduction": repro, "n_streams": int(len(per)), "by_condition": {}}
        for c, g in list(per.groupby(level="cond")) + [("all", per)]:
            seed_means = g.groupby(level="seed").mean()  # unit: the seed, mean over classes (and conditions)
            gap = (seed_means["no_update"] - seed_means["oracle"]).to_numpy()
            row = {
                "mean_cost": {k: round(float(v), 2) for k, v in seed_means.mean().items()},
                "oracle_saving_vs_no_update": round(float(gap.mean()), 2),
                "oracle_saving_ci95": _boot(gap, rng),
                "oracle_saving_share": round(float(gap.mean() / seed_means["no_update"].mean()), 4),
                "streams_where_oracle_beats_no_update_by_1pct": round(
                    float(np.mean(g["oracle"] < 0.99 * g["no_update"])), 4
                ),
            }
            eta = {}
            for k in seed_means.columns:
                if k in ("no_update", "oracle"):
                    continue
                saved = (seed_means["no_update"] - seed_means[k]).to_numpy()
                eta[k] = round(float(saved.mean() / gap.mean()), 3) if gap.mean() > 1.0 else None
            row["recovered_share"] = eta
            out["by_condition"][c] = row
        orc = df[df.policy == "oracle"]
        out["oracle_buys_per_stream"] = round(float(orc.groupby(["seed", "target", "cond"]).updated.sum().mean()), 3)
        res[amd] = out
    path("results", "oracle", "analysis.json").write_text(json.dumps(res, indent=2))
    path("docs", "RESULTS_ORACLE.md").write_text(report(res))
    return res


NAMES = {
    "no_update": "No update",
    "always_update": "Update every period",
    "tuned_gate": "Gate every period",
    "calibrated_gate": "Calibrated gate",
    "certified_gate": "Certified gate",
    "drift_only": "Drift fires, no gate",
    "drift_gate": "ShiftGuard (drift fires, gated)",
    "cost_gate": "ShiftGuard, cost-aware",
    "oracle": "Hindsight oracle",
}


def report(res: dict) -> str:
    L = [
        "# Hindsight oracle check (exploratory, not pre-registered)",
        "",
        "Generated by `python -m shiftguard.oracle_check`. Asked for by an outside review: on the two long real",
        "streams, how much could any updating policy save over never updating at the declared prices, and how",
        "much of that does each policy recover? The oracle sees every period's test images and picks, by",
        "exhaustive search, the cheapest sequence of buy-and-deploy or keep choices; it buys the same labels",
        "(wrong ones included) at the same prices. Mean declared cost per stream; the unit is the seed.",
        "",
    ]
    for amd in AMENDMENTS:
        if amd not in res:
            continue
        r = res[amd]
        rp = r["reproduction"]
        L += [
            f"## {r['name']}",
            "",
            f"{r['n_streams']} streams. Re-run reproduces the committed policy rows: {rp['cost_equal_share']:.1%} of "
            f"{rp['rows_compared']} rows equal, largest difference {rp['max_abs_cost_diff']}. The oracle bought labels "
            f"{r['oracle_buys_per_stream']} times per stream on average.",
            "",
            "| Condition | No update | Oracle | Oracle saving (95% CI) | Streams with oracle >1% cheaper | "
            "ShiftGuard cost-aware | Recovered share |",
            "|---|---|---|---|---|---|---|",
        ]
        for c, v in r["by_condition"].items():
            mc = v["mean_cost"]
            eta = v["recovered_share"].get("cost_gate")
            L.append(
                f"| {c} | {mc['no_update']:.1f} | {mc['oracle']:.1f} | {v['oracle_saving_vs_no_update']:.1f} "
                f"[{v['oracle_saving_ci95'][0]:.1f}, {v['oracle_saving_ci95'][1]:.1f}] | "
                f"{v['streams_where_oracle_beats_no_update_by_1pct']:.0%} | {mc.get('cost_gate', float('nan')):.1f} | "
                f"{'n/a' if eta is None else f'{eta:.2f}'} |"
            )
        L += [
            "",
            "Recovered share of the oracle's saving, all conditions (negative: costs more than never updating):",
            "",
        ]
        for k, e in r["by_condition"]["all"]["recovered_share"].items():
            L.append(f"- {NAMES.get(k, k)}: {'n/a (no material saving available)' if e is None else f'{e:.2f}'}")
        L.append("")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="analyse")
    ap.add_argument("--amendment", default="amendment30")
    ap.add_argument("--classes", nargs="+")
    ap.add_argument("--seeds", type=int, nargs="+")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.amendment, a.classes, a.seeds)
    else:
        print(json.dumps(analyse(), indent=1)[:4000])
