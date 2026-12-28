"""Idea search round 4, kill test V (docs/IDEA_SEARCH.md): DISCERN's cost advantage over our rule, with and
without check labels reused for training, from the *_killv runs on the results branch.

    python scripts/idea_kill_v.py > results/idea_search/kill_v.json
"""

import io
import json
import subprocess

import pandas as pd

BRANCH = "origin/amendment34-results"
POL = ["rec_strat_k16", "rec_strat_k16_noreuse", "rec_discern_w", "rec_discern_w_noreuse", "no_update", "oracle"]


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
        fs = [f for f in ls if f.startswith(w + "_") and "_killv/" in f and f.endswith(".csv")]
        d = pd.concat([show(f) for f in fs])
        sc = d.groupby(["seed", "target", "noisy", "start", "policy"]).cost.sum().unstack("policy")
        m = sc[POL].mean()
        lab = d.groupby("policy").labels.sum() / len(sc)
        adv_reuse = float(m["rec_strat_k16"] - m["rec_discern_w"])
        adv_no = float(m["rec_strat_k16_noreuse"] - m["rec_discern_w_noreuse"])
        res[w] = {
            "jobs": len(fs),
            "streams": int(len(sc)),
            "mean_cost": m.round(1).to_dict(),
            "labels_per_stream": lab[POL[:4]].round(1).to_dict(),
            "discern_advantage_with_reuse": round(adv_reuse, 1),
            "discern_advantage_without_reuse": round(adv_no, 1),
            "pass": bool(adv_reuse > 0 and adv_no <= 0.5 * adv_reuse),
        }
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main()
