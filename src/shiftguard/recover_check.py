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

BASES = {"amendment29": "CLEAR-10 (DINOv2)", "amendment30": "WCS camera traps"}


def cfg_for(base: str, sub: str) -> tuple[dict, dict]:
    p = frozen_params(load_params())
    a32 = p["amendment32"]
    variants = a32["design_grid"] if sub == "design" else [a32["chosen"]]
    cfg = {**p["amendment19"], **p["amendment26"], **p[base], "baselines": True, "oracle": True, "recover": variants}
    return p, cfg


def run(base: str, classes, seeds, sub: str) -> None:
    p, cfg = cfg_for(base, sub)
    man, X = cs.load_data(cfg.get("backbone", "dinov2_vits14"), cfg.get("dataset", "clear10"))
    d = path("results", "amendment32", base, sub, "x").parent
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
    fs = sorted(path("results", "amendment32", base, sub, "x").parent.glob("*.csv"))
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="analyse", choices=["run", "design", "analyse"])
    ap.add_argument("--base", default="amendment29")
    ap.add_argument("--classes", nargs="+", default=[])
    ap.add_argument("--seeds", nargs="+", type=int, default=[])
    ap.add_argument("--sub", default="runs")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.base, a.classes, a.seeds, a.sub)
    elif a.cmd == "design":
        print(json.dumps(design(), indent=2))
