"""Review limits stress test (exploratory, not pre-registered; asked for by an outside review).

Amendment 8's review rule sends uncertain parts to a person who is always right and never runs out of
time. Here the same streams (every Amendment 8 part and scenario, Amendment 24's seeds 2600-2602) are
re-run with: a cap on the share of each batch that can be reviewed (the most uncertain parts are kept,
the rest decided automatically), reviewers who are wrong on a share of parts, and dearer or cheaper
reviews (the review rule's threshold follows the price, so these are re-runs, not repricing). A missed
defect priced above a false reject is applied afterwards from the counts, so the rule's threshold does
not adapt to it (stated as a limit).

  python -m shiftguard.review_limits run --part m2ad_view --seed 2600
  python -m shiftguard.review_limits
"""

from __future__ import annotations

import argparse
import copy
import json

import pandas as pd
from joblib import Parallel, delayed

from . import simulate as S
from .amendment8 import PARTS, params_for, scenarios
from .config import path

POLICIES = ["static", "static_chow", "drift_gate_chow", "sg_chow"]
SETTINGS = {
    "base": {"capacity": 1.0, "reviewer_accuracy": 1.0, "review_price": 0.1},
    "cap40": {"capacity": 0.4, "reviewer_accuracy": 1.0, "review_price": 0.1},
    "cap20": {"capacity": 0.2, "reviewer_accuracy": 1.0, "review_price": 0.1},
    "cap10": {"capacity": 0.1, "reviewer_accuracy": 1.0, "review_price": 0.1},
    "cap5": {"capacity": 0.05, "reviewer_accuracy": 1.0, "review_price": 0.1},
    "acc95": {"capacity": 1.0, "reviewer_accuracy": 0.95, "review_price": 0.1},
    "acc90": {"capacity": 1.0, "reviewer_accuracy": 0.9, "review_price": 0.1},
    "price05": {"capacity": 1.0, "reviewer_accuracy": 1.0, "review_price": 0.05},
    "price20": {"capacity": 1.0, "reviewer_accuracy": 1.0, "review_price": 0.2},
    "price30": {"capacity": 1.0, "reviewer_accuracy": 1.0, "review_price": 0.3},
}
SEEDS = (2600, 2601, 2602)
FN_WEIGHTS = (1, 5, 20)


def _one(p, part, seed, scenario, setting):
    backbone, ext = PARTS[part]
    q = copy.deepcopy(p)
    st = SETTINGS[setting]
    q["review_limits"] = {"capacity": st["capacity"], "reviewer_accuracy": st["reviewer_accuracy"]}
    q["costs"] = {**q["costs"], "reviewed_item": st["review_price"]}
    rows = S.run_seed(q, backbone, seed, scenarios=[scenario], policies=POLICIES, external=ext or False)[0]
    for r in rows:
        r["part"], r["setting"] = part, setting
    return rows


def run(part: str, seed: int, n_jobs: int = 4) -> None:
    p = params_for(part)
    every, _ = scenarios(part)
    jobs = [(sc, st) for sc in every for st in SETTINGS]
    out = Parallel(n_jobs=n_jobs)(delayed(_one)(p, part, seed, sc, st) for sc, st in jobs)
    df = pd.DataFrame([r for o in out for r in o])
    d = path("results", "review_limits", "runs", "x").parent
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / f"{part}_{seed}.csv", index=False)


def cost(df: pd.DataFrame, w: float) -> pd.Series:
    """Declared cost with reviewer errors counted as decision errors and a missed defect priced w."""
    price = df.setting.map({k: v["review_price"] for k, v in SETTINGS.items()})
    fp_auto = df.decision_errors - df.auto_missed_defects
    fp_rev = df.review_errors - df.review_missed_defects
    errs = fp_auto + fp_rev + w * (df.auto_missed_defects + df.review_missed_defects)
    return (
        errs
        + 25 * df.harmful_updates
        + 10 * df.unnecessary_retrains
        + 0.1 * df.verified_labels
        + price * df.reviewed_items
    )


def analyse() -> dict:
    fs = sorted(path("results", "review_limits", "runs", "x").parent.glob("*.csv"))
    if not fs:
        return {}
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    res = {
        "note": "exploratory, not pre-registered",
        "parts": sorted(df.part.unique()),
        "seeds": sorted(df.seed.unique().tolist()),
    }
    for w in FN_WEIGHTS:
        df[f"cost_w{w}"] = cost(df, w)
    tab = {}
    for (part, setting), g in df.groupby(["part", "setting"]):
        m = (
            g.groupby(["seed", "policy"])[[f"cost_w{w}" for w in FN_WEIGHTS] + ["review_coverage"]]
            .mean()
            .groupby("policy")
            .mean()
        )
        tab.setdefault(part, {})[setting] = {
            pol: {
                **{f"w{w}": round(float(m.loc[pol, f"cost_w{w}"]), 1) for w in FN_WEIGHTS},
                "review_share": round(float(m.loc[pol, "review_coverage"]), 3),
            }
            for pol in m.index
        }
    res["per_part"] = tab
    # where each policy wins: the cheapest policy per part, setting and missed-defect weight
    wins = {}
    for sts in tab.values():
        for pols in sts.values():
            for w in FN_WEIGHTS:
                best = min(pols, key=lambda k: pols[k][f"w{w}"])
                wins.setdefault(best, 0)
                wins[best] += 1
    res["wins"] = wins
    res["cells"] = int(len(tab) * len(SETTINGS) * len(FN_WEIGHTS))
    path("results", "review_limits", "analysis.json").write_text(json.dumps(res, indent=2))
    path("docs", "RESULTS_REVIEW_LIMITS.md").write_text(report(res))
    return res


NAMES = {
    "static": "Never update, no review rule",
    "static_chow": "Never update + review rule",
    "drift_gate_chow": "Retrain on alarm through the gate + rule",
    "sg_chow": "ShiftGuard + rule",
}


def report(res: dict) -> str:
    L = [
        "# Review limits stress test (exploratory, not pre-registered)",
        "",
        "Generated by `python -m shiftguard.review_limits`. Declared cost per run with reviewer errors counted as "
        "decision errors; w is the price of a missed defect (a false reject costs 1). Seeds 2600-2602, every scenario.",
        "",
    ]
    L += [
        f"Cheapest policy across {res['cells']} cells (part x setting x w): "
        + ", ".join(f"{NAMES.get(k, k)} {v}" for k, v in sorted(res["wins"].items(), key=lambda x: -x[1])),
        "",
    ]
    for part, sts in res["per_part"].items():
        L += [
            f"## {part}",
            "",
            "| Setting | " + " | ".join(f"{NAMES[p]} (w=1 / 5 / 20; review share)" for p in POLICIES) + " |",
            "|---|" + "---|" * len(POLICIES),
        ]
        for st in SETTINGS:
            if st not in sts:
                continue
            cells = []
            for pol in POLICIES:
                v = sts[st].get(pol)
                cells.append("" if v is None else f"{v['w1']} / {v['w5']} / {v['w20']}; {v['review_share']:.0%}")
            L.append(f"| {st} | " + " | ".join(cells) + " |")
        L.append("")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="analyse")
    ap.add_argument("--part")
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.part, a.seed)
    else:
        print(json.dumps(analyse(), indent=1)[:3000])
