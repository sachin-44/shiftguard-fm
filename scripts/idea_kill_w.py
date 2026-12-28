"""Idea search round 4, kill test W (docs/IDEA_SEARCH.md): sign accuracy of three estimates of a
candidate's gain on the period it will serve, from the *_design45_lag1_wdiag runs on the results branch.

    python scripts/idea_kill_w.py > results/idea_search/kill_w.json
"""

import io
import json
import subprocess

import numpy as np
import pandas as pd

BRANCH = "origin/amendment34-results"
EST = ["w_unw", "w_dsc", "w_iw"]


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
        fs = [f for f in ls if f.startswith(w + "_") and "_design45_lag1_wdiag/" in f and f.endswith(".csv")]
        d = pd.concat([show(f) for f in fs])
        r = d[(d.policy == "rec_strat_k16") & d.w_true.notna()]
        s = r[r.w_true.abs() > 0.01]
        acc = {k: float((np.sign(s[k]) == np.sign(s.w_true)).mean()) for k in EST if s[k].notna().any()}
        si = s[s.w_iw.notna()]
        acc_iw = {k: float((np.sign(si[k]) == np.sign(si.w_true)).mean()) for k in EST}
        res[w] = {
            "jobs": len(fs),
            "candidates": int(len(r)),
            "used": int(len(s)),
            "sign_acc": acc,
            "sign_acc_where_iw": acc_iw,
            "n_iw": int(len(si)),
            "median_ess": float(r.w_ess.median()),
            "spearman": {k: float(s[[k, "w_true"]].corr("spearman").iloc[0, 1]) for k in EST},
        }
        res[w]["pass"] = bool(acc_iw["w_iw"] >= acc_iw["w_dsc"] + 0.10 and res[w]["median_ess"] >= 0.2)
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main()
