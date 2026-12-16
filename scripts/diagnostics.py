"""Exploratory diagnostics on the committed Amendment 1 confirmatory runs (seeds 400-409).

Not part of the pre-registered analysis: nothing here was declared in docs/AMENDMENT_1.md, no
model is refit and no threshold is changed. It reads results/stream/stream_runs.csv and
results/stream/stream_traces.json and asks two questions the confirmatory tests left open:

1. Where does ShiftGuard's extra cost over `static` come from? (cost split into its five terms,
   per scenario)
2. Why does ShiftGuard rarely adapt under persistent shifts where retraining helps
   (`drift_only` makes fewer decision errors there)? (which controller rule fired after the change)

Writes results/diagnostics/diagnostics.json and docs/paper/tables/diag_cost_terms.dat.

  python scripts/diagnostics.py
"""

from __future__ import annotations

import collections
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TERMS = {  # params.yaml costs, Amendment 1
    "decision_errors": 1.0,
    "harmful_updates": 25.0,
    "unnecessary_retrains": 10.0,
    "verified_labels": 0.1,
    "reviewed_items": 0.1,
}
CHANGE_AT = 8  # first shifted batch
PERSISTENT = ["blur", "heavy_blur", "lens_dirt", "jpeg", "camera_shift"]
HARMFUL = ["contaminated", "failed_update"]


def exact_sign_flip(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    obs = abs(x.mean())
    hits = sum(abs((x * np.array(s)).mean()) >= obs - 1e-12 for s in itertools.product([1, -1], repeat=len(x)))
    return hits / 2 ** len(x)


def paired(a: pd.Series, b: pd.Series) -> dict:
    d = (a - b).to_numpy()
    return {
        "mean_diff": float(d.mean()),
        "seeds_lower": int((d < 0).sum()),
        "n": int(len(d)),
        "p_exact": exact_sign_flip(d),
    }


def main() -> None:
    runs = pd.read_csv(ROOT / "results" / "stream" / "stream_runs.csv")
    traces = json.loads((ROOT / "results" / "stream" / "stream_traces.json").read_text())
    out: dict = {
        "status": "exploratory, not pre-registered; read from the committed confirmatory runs",
        "source": "results/stream/stream_runs.csv, results/stream/stream_traces.json (seeds 400-409)",
    }

    # 1. cost terms, ShiftGuard minus static, totals per seed then averaged
    per_seed = runs.groupby(["seed", "policy"])[list(TERMS)].sum()
    terms = {}
    for other in ["static", "unc_review", "drift_only", "sg_budget"]:
        diff = (per_seed.xs("shiftguard", level=1) - per_seed.xs(other, level=1)).mean()
        terms[other] = {k: {"count": float(diff[k]), "cost": float(diff[k] * w)} for k, w in TERMS.items()}
    out["cost_terms_shiftguard_minus"] = terms

    # per scenario: mean cost of each term for the main policies
    pols = ["static", "unc_review", "drift_only", "shiftguard", "sg_budget"]
    sc = runs[runs.policy.isin(pols)].groupby(["scenario", "policy"])[list(TERMS)].mean()
    out["per_scenario"] = {f"{s}|{p}": {k: float(sc.loc[(s, p), k]) for k in TERMS} for s, p in sc.index}

    # 2. where retraining helps: decision errors, drift_only minus static, persistent shifts
    help_rows = {}
    for s in PERSISTENT + HARMFUL:
        r = runs[runs.scenario == s].set_index(["seed", "policy"])["decision_errors"]
        help_rows[s] = {
            "drift_only_minus_static": paired(r.xs("drift_only", level=1), r.xs("static", level=1)),
            "shiftguard_minus_static": paired(r.xs("shiftguard", level=1), r.xs("static", level=1)),
        }
    out["decision_errors_by_scenario"] = help_rows

    # 3. which rule fired after the change, ShiftGuard, by scenario
    rules = collections.defaultdict(collections.Counter)
    for key, tr in traces.items():
        seed, scen, pol = key.split("|")
        if pol != "shiftguard":
            continue
        for b in tr:
            if b["t"] >= CHANGE_AT:
                rules[scen][b["rule"]] += 1
    out["rules_after_change"] = {
        s: {r: c / sum(cnt.values()) for r, c in sorted(cnt.items())} for s, cnt in rules.items()
    }
    sg = (
        runs[runs.policy == "shiftguard"]
        .groupby("scenario")[["promotions", "investigations", "verified_labels"]]
        .mean()
    )
    out["shiftguard_per_scenario"] = {s: {k: float(v) for k, v in row.items()} for s, row in sg.iterrows()}

    # 4. declared ablation without INVESTIGATE, compared descriptively (exploratory p-values)
    tot = runs.groupby(["seed", "policy"])[["operational_cost", "harmful_updates", "decision_errors"]].sum()
    out["ablation_no_investigate"] = {
        f"{m}|{b}": paired(tot.xs("sg_no_investigate", level=1)[m], tot.xs(b, level=1)[m])
        for m in ["operational_cost", "harmful_updates", "decision_errors"]
        for b in ["static", "unc_review", "shiftguard", "drift_only"]
    }

    dest = ROOT / "results" / "diagnostics"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "diagnostics.json").write_text(json.dumps(out, indent=2))

    # data for the figure (drawn by pgfplots in the paper): extra cost of ShiftGuard over static,
    # split by term, per scenario, mean per run
    order = [
        "stable",
        "lighting",
        "prevalence",
        "blur",
        "camera_shift",
        "jpeg",
        "heavy_blur",
        "lens_dirt",
        "contaminated",
        "failed_update",
    ]
    lines = ["scenario " + " ".join(TERMS)]
    for s in order:
        vals = [(sc.loc[(s, "shiftguard"), k] - sc.loc[(s, "static"), k]) * w for k, w in TERMS.items()]
        lines.append(s.replace("_", "-") + " " + " ".join(f"{v:.3f}" for v in vals))
    tab = ROOT / "docs" / "paper" / "tables"
    tab.mkdir(parents=True, exist_ok=True)
    (tab / "diag_cost_terms.dat").write_text("\n".join(lines) + "\n")
    print(json.dumps({k: out[k] for k in ["cost_terms_shiftguard_minus", "shiftguard_per_scenario"]}, indent=1)[:3000])


if __name__ == "__main__":
    main()
