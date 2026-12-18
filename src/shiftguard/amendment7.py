"""Amendment 7 analysis (docs/AMENDMENT_7.md): the frozen Amendment 6 drift check and controller
on M2AD, two worlds (camera change `m2ad_view`, lighting change `m2ad_light`), fresh seeds
1100-1109. Declared before any M2AD image was read: family C (does the frozen check catch each
world's change? one-sided exact sign-flip test on the per-seed post-change flagged share minus
0.5, two tests, Holm) with a descriptive noise bound, and family D (the four Amendment 5/6
comparisons in each world, eight tests, Holm).

Reads results/amendment7/<world>/runs.csv and trigger.json (scripts/merge_amendment7.py), writes
results/amendment7/analysis.json.

  python -m shiftguard.amendment7
"""

from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd

from .amendment2 import ablations, compare, totals, verdict
from .amendment6 import EXPLORATORY, FAMILY_A
from .config import load_params, path
from .simulate import EXTERNAL_SCENARIOS
from .stats import holm

CATCH, NOISY = 0.5, 0.05  # declared in docs/AMENDMENT_7.md, section 6


def sign_flip_greater(x: np.ndarray) -> float:
    """Exact one-sided sign-flip p-value for mean(x) > 0 (all 2^n sign patterns)."""
    obs = float(np.mean(x))
    means = [float(np.mean(x * np.array(s))) for s in itertools.product((1, -1), repeat=len(x))]
    return float(np.mean([m >= obs - 1e-12 for m in means]))


def load(world: str, seeds: list[int]) -> pd.DataFrame | None:
    f = path("results", "amendment7", world, "runs.csv")
    if not f.exists():
        return None
    runs = pd.read_csv(f)
    return runs[runs.seed.isin(seeds)]


def main() -> None:
    p = load_params()
    a7 = p["amendment7"]
    seeds = a7["seeds"]
    res: dict = {"declared_in": "docs/AMENDMENT_7.md", "seeds": seeds, "parts": {}}
    tots, fam_c = {}, []
    for world in a7["worlds"]:
        runs = load(world, seeds)
        if runs is None:
            continue
        tot = totals(runs, EXTERNAL_SCENARIOS)
        tots[world] = tot
        trig = json.loads(path("results", "amendment7", world, "trigger.json").read_text())
        post = np.array(
            [trig["per_seed"][str(s)]["post_change_flagged_share"] for s in seeds if str(s) in trig["per_seed"]]
        )
        fam_c.append(
            {
                "world": world,
                "n_seeds": len(post),
                "mean_post_change_flagged_share": round(float(post.mean()), 4),
                "min_post_change_flagged_share": round(float(post.min()), 4),
                "seeds_above_half": int((post > CATCH).sum()),
                "p_value": sign_flip_greater(post - CATCH),
            }
        )
        st = runs[runs.policy == "static"].groupby("scenario").post_change_oracle_ba.mean()
        m = tot.groupby("policy").operational_cost.mean()
        per = runs.groupby(["policy", "seed"])[["retrains", "promotions"]].sum().groupby("policy").mean()
        res["parts"][world] = {
            "n_seeds": int(runs.seed.nunique()),
            "totals_mean": tot.groupby("policy").mean(numeric_only=True).drop(columns="seed").round(3).to_dict(),
            "trigger": trig,
            "too_noisy": bool(trig["pre_change_flagged_share"] > NOISY),
            "static_balanced_accuracy_before_change": round(float(st["ext_stable"]), 4),
            "static_balanced_accuracy_after_change": round(float(st["real_lighting"]), 4),
            "sg_review_saving_share_of_static_cost": round(float(1 - m["sg_review"] / m["static"]), 4),
            "exploratory": [compare(tot, *c) for c in EXPLORATORY],
            "ablations_exploratory": ablations(tot),
            "retrains_per_seed": per["retrains"].round(2).to_dict(),
            "promotions_per_seed": per["promotions"].round(2).to_dict(),
        }
    if fam_c:
        for r, pa in zip(fam_c, holm([r["p_value"] for r in fam_c]), strict=True):
            r["p_holm"] = pa
            r["catches_change"] = bool(pa < 0.05)
            r["too_noisy"] = res["parts"][r["world"]]["too_noisy"]
            r["caveat_cleared"] = bool(r["catches_change"] and not r["too_noisy"])
        res["family_C"] = fam_c
    if tots:
        rows = [{"world": w, **compare(t, *c)} for w, t in tots.items() for c in FAMILY_A]
        for r, pa in zip(rows, holm([r["p_value"] for r in rows]), strict=True):
            r["p_holm"] = pa
            r["verdict"] = verdict(pa, r["mean_diff"])
        res["family_D"] = rows
    res["complete"] = set(tots) == set(a7["worlds"])
    out = path("results", "amendment7", "analysis.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)))
    print(json.dumps({k: res.get(k) for k in ("family_C", "family_D")}, indent=1, default=str))


if __name__ == "__main__":
    main()
