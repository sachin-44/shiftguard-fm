"""Idea search round 4, kill test K (docs/IDEA_SEARCH.md): the ceiling gain of picking, per period, the
better of the usual candidate and a window candidate, from the *_design45_lag1_kdiag runs.

    python scripts/idea_kill_k.py > results/idea_search/kill_k.json
"""

import io
import json
import subprocess

import numpy as np
import pandas as pd

BRANCH = "origin/amendment34-results"


def show(f: str) -> pd.DataFrame:
    txt = subprocess.run(["git", "show", f"{BRANCH}:{f}"], capture_output=True, text=True, check=True).stdout
    return pd.read_csv(io.StringIO(txt))


def main() -> dict:
    subprocess.run(["git", "fetch", "-q", "origin", "amendment34-results"], check=True)
    ls = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", BRANCH], capture_output=True, text=True, check=True
    ).stdout.split()
    res = {}
    for w in ["a35_m2ad_light", "a35_m2ad_view"]:
        fs = [f for f in ls if f.startswith(w + "_") and "_design45_lag1_kdiag/" in f and f.endswith(".csv")]
        if not fs:
            continue
        d = pd.concat([show(f) for f in fs])
        r = d[(d.policy == "rec_strat_k16") & d.k_cum.notna() & d.k_win.notna()]
        best = np.maximum(r.k_cum, r.k_win)
        lift = float((best.mean() - r.k_cum.mean()) / r.k_cum.abs().mean())
        res[w] = {
            "jobs": len(fs),
            "candidates": int(len(r)),
            "mean_cum": round(float(r.k_cum.mean()), 4),
            "mean_win": round(float(r.k_win.mean()), 4),
            "mean_best": round(float(best.mean()), 4),
            "share_win_better": round(float((r.k_win > r.k_cum).mean()), 3),
            "lift_over_cum": round(lift, 3),
            "pass": bool(lift >= 0.30),
        }
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main()
