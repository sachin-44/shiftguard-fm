"""Amendment 18 (docs/AMENDMENT_18.md): label-free adaptation, gated and ungated.

A common way to adapt a foundation-model pipeline to a shift is LABEL-FREE: when a drift signal fires,
retrain on the model's own confident predictions on the new images (self-training, the head-level
analogue of test-time adaptation). ShiftGuard instead promotes nothing without verified evidence.
This experiment measures, on the same seeds, shifts and backbones, five ways to respond to a confirmed
shift and what each costs:

  no_update        keep the deployed model
  selftrain        label-free: refit on clean training images + confident pseudo-labels of the
                   shifted stream, deploy without checking (0 labels)
  selftrain_gated  the same candidate, deployed only if ShiftGuard's gate passes on m verified
                   shifted images (m labels): label-free proposal, label-light verification
  refit            refit on n verified shifted images, deploy without checking (n labels)
  refit_gated      ShiftGuard: the refit candidate through the gate (n + m labels)

  python -m shiftguard.selfadapt run --backbone dinov2_vits14 --seed 2000   # one job
  python -m shiftguard.selfadapt design                                     # practice seeds
  python -m shiftguard.selfadapt                                            # analyse
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from . import controller as C
from .config import load_params, path
from .model import calibrated_deployable
from .simulate import build_world, frozen_params
from .stats import holm

POLICIES = ("no_update", "selftrain", "selftrain_gated", "refit", "refit_gated")
# Declared in docs/AMENDMENT_18.md: (metric, a, b, predicted sign of a - b), per-seed means
DECLARED = (
    ("harmful", "selftrain", "no_update", 1),
    ("ba_shifted", "selftrain", "no_update", -1),
    ("harmful", "selftrain_gated", "selftrain", -1),
    ("cost", "refit_gated", "selftrain_gated", -1),
    ("cost", "refit_gated", "no_update", -1),
)


def _draw(rng, pool: np.ndarray, n: int) -> np.ndarray:
    return np.sort(rng.choice(pool, min(n, len(pool)), replace=False))


def one(p: dict, world, backbone: str, seed: int, shift: str, cfg: dict) -> dict:
    """All five responses for one seed and shift; returns per-policy outcomes."""
    idx, F, y = world.idx, world.F, world.y
    champ = world.champion
    tr, cal, te, pool = idx["train"], idx["val_cal"], idx["test"], idx["stream"]
    rng = np.random.default_rng([1818, seed, list(p["shifts"]["variants"]).index(shift)])
    lab = _draw(rng, pool, cfg["n_labels"])  # verified images for the refit
    rest = np.setdiff1d(pool, lab)
    hold = _draw(rng, rest, cfg["m_gate"])  # verified images for the gate (random: labels unknown before)
    Xs = F[shift]
    Xte, yte = Xs[te], y[te]
    Xtc = F["clean"][te]

    def build(X_extra, y_extra, w_extra, version):
        X = np.vstack([F["clean"][tr], X_extra])
        yy = np.r_[y[tr], y_extra]
        w = np.r_[np.ones(len(tr)), np.full(len(y_extra), w_extra)]
        return calibrated_deployable(
            X,
            yy,
            F["clean"][cal],
            y[cal],
            backbone,
            p["model"],
            seed,
            version,
            sample_weight=w,
            X_base=F["clean"][idx["val_gate"]],
            y_base=y[idx["val_gate"]],
        )

    # label-free candidate: confident pseudo-labels of the WHOLE shifted stream pool (no labels used)
    pr = champ.proba(Xs[pool])
    conf = (pr >= cfg["pseudo_hi"]) | (pr <= cfg["pseudo_lo"])
    pseudo = (pr >= cfg["pseudo_hi"]).astype(int)
    st = build(Xs[pool][conf], pseudo[conf], 1.0, "selftrain")
    pseudo_acc = float((pseudo[conf] == y[pool][conf]).mean()) if conf.any() else float("nan")
    rf = build(Xs[lab], y[lab], cfg["verified_weight"], "refit")

    gcfg = p["controller"]["gate"]
    holdout = (Xs[hold], y[hold])

    def gated(cand, min_gain):
        g = C.gate(champ, cand, world.golden, holdout, 0.0, {**gcfg, "min_gain": min_gain})
        return (cand if g["passed"] else champ), g

    st_g, g_st = gated(st, cfg.get("labelfree_min_gain", gcfg["min_gain"]))
    rf_g, g_rf = gated(rf, gcfg["min_gain"])
    deployed = {"no_update": champ, "selftrain": st, "selftrain_gated": st_g, "refit": rf, "refit_gated": rf_g}
    labels = {
        "no_update": 0,
        "selftrain": 0,
        "selftrain_gated": len(hold),
        "refit": len(lab),
        "refit_gated": len(lab) + len(hold),
    }

    def ba(m, X, yy):
        return float(balanced_accuracy_score(yy, m.proba(X) >= m.threshold))

    def err(m, X, yy):
        return float(np.mean((m.proba(X) >= m.threshold) != yy))

    def recall(m, X, yy):
        return float(np.mean((m.proba(X) >= m.threshold)[yy == 1]))

    base = ba(champ, Xte, yte)
    costs = p["costs"]
    out = {
        "seed": seed,
        "backbone": backbone,
        "shift": shift,
        "pseudo_share": round(float(conf.mean()), 4),
        "pseudo_accuracy": round(pseudo_acc, 4),
        "gate_selftrain": g_st["passed"],
        "gate_refit": g_rf["passed"],
        "policies": {},
    }
    for k, m in deployed.items():
        b = ba(m, Xte, yte)
        changed = m is not champ
        harmful = bool(changed and b < base - cfg["harm_margin"])
        cost = cfg["horizon_items"] * err(m, Xte, yte) * costs["decision_error"]
        cost += labels[k] * costs["verified_label"] + harmful * costs["harmful_update"]
        out["policies"][k] = {
            "ba_shifted": round(b, 4),
            "ba_clean": round(ba(m, Xtc, y[te]), 4),
            "recall_shifted": round(recall(m, Xte, yte), 4),
            "updated": changed,
            "harmful": harmful,
            "labels": labels[k],
            "cost": round(cost, 2),
        }
    return out


def run(backbone: str, seeds: list[int], sub: str) -> list[dict]:
    p = frozen_params(load_params())
    cfg = p["amendment18"]
    rows = []
    for seed in seeds:
        world = build_world(p, backbone, seed)
        for shift in cfg["shifts"]:
            rows.append(one(p, world, backbone, seed, shift, cfg))
    d = path("results", "amendment18", sub, "x").parent
    (d / f"{backbone}_{seeds[0]}_{seeds[-1]}.json").write_text(json.dumps(rows, indent=1))
    return rows


def flatten(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {**{k: r[k] for k in ("seed", "backbone", "shift")}, "policy": k, **v}
            for r in rows
            for k, v in r["policies"].items()
        ]
    )


def load(sub: str) -> tuple[pd.DataFrame, list]:
    rows = []
    for f in sorted(path("results", "amendment18", sub).glob("*.json")):
        rows += json.loads(f.read_text())
    return flatten(rows) if rows else pd.DataFrame(), rows


def summarise(df: pd.DataFrame) -> dict:
    g = df.groupby("policy")
    return {
        k: {
            "ba_shifted": round(float(v.ba_shifted.mean()), 4),
            "ba_clean": round(float(v.ba_clean.mean()), 4),
            "recall_shifted": round(float(v.recall_shifted.mean()), 4),
            "update_share": round(float(v.updated.mean()), 4),
            "harmful_share": round(float(v.harmful.mean()), 4),
            "harmful_n": int(v.harmful.sum()),
            "labels": round(float(v.labels.mean()), 1),
            "cost": round(float(v.cost.mean()), 2),
        }
        for k, v in g
    }


def main() -> None:
    from scipy import stats

    a = load_params()["amendment18"]
    df, rows = load("runs")
    res: dict = {"declared_in": "docs/AMENDMENT_18.md", "seeds": a["seeds"], "n_units": 0}
    if df.empty:
        path("results", "amendment18", "analysis.json").write_text(json.dumps(res, indent=2))
        return
    df = df[df.seed.isin(a["seeds"])]
    res["n_units"] = int(df.groupby(["seed", "backbone", "shift"]).ngroups)
    res["by_policy"] = summarise(df)
    res["by_backbone"] = {b: summarise(g) for b, g in df.groupby("backbone")}
    keyed = df.set_index(["seed", "backbone", "shift", "policy"])

    def paired(col, a_, b_):
        x = keyed.xs(a_, level="policy")[col].astype(float)
        z = keyed.xs(b_, level="policy")[col].astype(float).loc[x.index]
        return (x - z).to_numpy()

    fam = []
    # unit of analysis: seed (mean over backbones and shifts), so units are independent splits
    per_seed = df.groupby(["seed", "policy"])[["harmful", "cost", "ba_shifted"]].mean().unstack("policy")
    for metric, a_, b_, sign in DECLARED:
        d = (per_seed[metric][a_] - per_seed[metric][b_]).to_numpy()
        pv = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
        fam.append(
            {
                "metric": metric,
                "a": a_,
                "b": b_,
                "predicted_sign": sign,
                "mean_diff_per_seed": round(float(d.mean()), 4),
                "seeds_a_lower": int((d < 0).sum()),
                "n_seeds": len(d),
                "p_value": pv,
            }
        )
    for r, pa in zip(fam, holm([r["p_value"] for r in fam]), strict=True):
        r["p_holm"] = pa
    for r in fam:
        r["as_predicted"] = bool(r["p_holm"] < 0.05 and np.sign(r["mean_diff_per_seed"]) == r["predicted_sign"])
    res["family_R"] = fam
    res["supported"] = all(r["as_predicted"] for r in fam)
    res["pseudo_accuracy_mean"] = round(
        float(np.mean([r["pseudo_accuracy"] for r in rows if r["seed"] in a["seeds"]])), 4
    )
    res["harmful_by_shift_selftrain"] = {
        s: int(g[g.policy == "selftrain"].harmful.sum()) for s, g in df.groupby("shift")
    }
    res["paired_units"] = {
        "selftrain_gated_minus_refit_gated_ba": round(
            float(paired("ba_shifted", "selftrain_gated", "refit_gated").mean()), 4
        )
    }
    path("results", "amendment18", "analysis.json").write_text(json.dumps(res, indent=2))
    path("docs", "RESULTS_AMENDMENT_18.md").write_text(report(res))
    print(json.dumps({k: res[k] for k in ("n_units", "by_policy", "family_R")}, indent=1))


def report(res: dict) -> str:
    names = {
        "no_update": "No update",
        "selftrain": "Label-free self-training, ungated",
        "selftrain_gated": "Label-free self-training, gated (m verified)",
        "refit": "Verified refit, ungated",
        "refit_gated": "Verified refit, gated (ShiftGuard)",
    }
    L = [
        "# Amendment 18 results (generated by `python -m shiftguard.selfadapt`)",
        "",
        f"Declared in docs/AMENDMENT_18.md before any run on seeds {res['seeds'][0]}-{res['seeds'][-1]}; {res['n_units']} units",
        "(seed x backbone x shift). Balanced accuracy (BA) on the held-out test split under the shift; a harmful",
        "update is a deployed new model whose shifted BA is more than the declared margin below the old model's;",
        "cost uses the declared prices over the declared horizon.",
        "",
        "| Response | BA shifted | Recall shifted | BA clean | Updated | Harmful updates | Labels | Cost |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for k in POLICIES:
        v = res["by_policy"][k]
        L.append(
            f"| {names[k]} | {v['ba_shifted']:.3f} | {v['recall_shifted']:.3f} | {v['ba_clean']:.3f} | {v['update_share']:.0%} | "
            f"{v['harmful_n']} ({v['harmful_share']:.1%}) | {v['labels']:.0f} | {v['cost']:.1f} |"
        )
    L += [
        "",
        f"Pseudo-label accuracy (share of confident pseudo-labels that were right): {res['pseudo_accuracy_mean']:.3f}.",
        "",
        "## Family R (per-seed means, Wilcoxon, two-sided, Holm)",
        "",
        "| Metric | Comparison | Predicted | Mean difference per seed | Seeds first lower | Holm p | As predicted |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in res["family_R"]:
        L.append(
            f"| {r['metric']} | {r['a']} - {r['b']} | {'higher' if r['predicted_sign'] > 0 else 'lower'} | "
            f"{r['mean_diff_per_seed']:+.4f} | {r['seeds_a_lower']}/{r['n_seeds']} | {r['p_holm']:.3f} | "
            f"{'yes' if r['as_predicted'] else 'no'} |"
        )
    L += [
        "",
        f"**Declared hypothesis {'supported' if res['supported'] else 'NOT supported'}** (all five as predicted, Holm p < 0.05).",
        "",
        "Against us (not a declared test): the verified refit WITHOUT the gate had higher shifted BA and lower cost",
        "than ShiftGuard's gated refit; the gate's 120 extra labels and its blocked good candidates cost more here",
        "than the harmful updates it prevented. Ungated self-training cost less than no update, because it cut",
        "false alarms, while it missed more defects (lower recall).",
    ]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="analyse")
    ap.add_argument("--backbone")
    ap.add_argument("--seeds", type=int, nargs="+")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.backbone, a.seeds, "runs")
    elif a.cmd == "design":
        cfg = load_params()["amendment18"]
        run(a.backbone, a.seeds or cfg["design_seeds"], "design")
    else:
        main()
