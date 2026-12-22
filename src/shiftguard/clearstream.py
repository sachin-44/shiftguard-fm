"""Amendment 26 (docs/AMENDMENT_26.md): ShiftGuard on a real, time-ordered stream (CLEAR-10, 2004-2014).

Each unit is one target class (one-vs-rest, prevalence 1/11, like a rare defect), one seed and one label
condition (clean crowd labels, or 25% of bought labels flipped). The model is deployed after the first
time bucket and then lives through nine more, in upload order. At the start of each period b (3 to 10)
every updating policy buys the same 200 verified labels from period b-1, and one candidate is refitted on
the original training images plus every label bought so far; gated policies also buy 120 holdout labels
from b-1 and decide whether to deploy it. The
deployed model is then scored on period b's test images, which no policy has seen: the future.

Policies: no_update, always_update (deploy every candidate), tuned_gate (ShiftGuard's frozen gate),
calibrated_gate (Amendment 21), certified_gate (Amendment 23, alpha 0.05).
Cost per period: horizon_items x error rate + 0.1 per verified label + 25 per harmful update (a deployed
new model whose balanced accuracy on period b's test images is more than 0.01 below the model it replaced).

  python -m shiftguard.clearstream run --classes bus camera --seeds 100 101 102 --sub design
  python -m shiftguard.clearstream                                                   # analyse
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from . import controller as C
from .config import load_params, path
from .model import calibrated_deployable, fit_head
from .simulate import frozen_params
from .stats import holm

POLICIES = ("no_update", "always_update", "tuned_gate", "calibrated_gate", "certified_gate")
GATED = POLICIES[2:]
# Declared in docs/AMENDMENT_26.md: (condition, metric, a, b, predicted sign of a - b), per-seed means
DECLARED = (
    ("small/clean", "ba", "tuned_gate", "no_update", 1),
    ("small/clean", "ba", "tuned_gate", "always_update", 1),
    ("small/noisy", "harmful", "tuned_gate", "always_update", -1),
    ("full/noisy", "harmful", "tuned_gate", "always_update", -1),
)


def load_data():
    c = load_params()["clear10"]
    man = pd.read_csv(path(c["dir"], "manifest.csv"))
    X = np.load(path(c["dir"], "dinov2_vits14.npz"))["features"]
    return man, X


def _split(rng, idx, y, fracs):
    out = {k: [] for k in fracs}
    for c in (0, 1):
        ii = rng.permutation(idx[y[idx] == c])
        cuts = np.cumsum([int(round(f * len(ii))) for f in fracs.values()])[:-1]
        for k, part in zip(fracs, np.split(ii, cuts), strict=True):
            out[k].append(part)
    return {k: np.sort(np.concatenate(v)) for k, v in out.items()}


def unit(p, man, X, target: str, seed: int, noisy: bool, cfg: dict, start: str = "full") -> list[dict]:
    y = (man.label.to_numpy() == target).astype(int)
    b, sp = man.bucket.to_numpy(), man.split.to_numpy()
    rng = np.random.default_rng(
        [2626, seed, sorted(man.label.unique()).index(target), int(noisy), int(start == "small")]
    )
    first = cfg["first_bucket"]
    base = _split(rng, np.nonzero((b == first) & (sp == "train"))[0], y, {"fit": 0.6, "cal": 0.2, "golden": 0.2})
    if start == "small":  # a small first labelled set: keep a stratified subsample of each part
        for k, n in cfg["small_start"].items():
            ii = base[k]
            keep = np.concatenate(
                [rng.choice(ii[y[ii] == c], int(round(n * np.mean(y[ii] == c))), replace=False) for c in (0, 1)]
            )
            base[k] = np.sort(keep)
    mcfg, gcfg, costs = p["model"], p["controller"]["gate"], p["costs"]
    golden = (X[base["golden"]], y[base["golden"]])

    def build(extra_rows, extra_y, version):
        Xtr = np.vstack([X[base["fit"]], X[extra_rows]]) if len(extra_rows) else X[base["fit"]]
        ytr = np.r_[y[base["fit"]], extra_y]
        w = np.r_[np.ones(len(base["fit"])), np.full(len(extra_y), cfg["verified_weight"])]
        return calibrated_deployable(
            Xtr,
            ytr,
            X[base["cal"]],
            y[base["cal"]],
            "dinov2_vits14",
            mcfg,
            seed,
            version,
            sample_weight=w,
            X_base=golden[0],
            y_base=golden[1],
        )

    def noise_fit(Xa, ya):
        w = np.r_[np.ones(len(base["fit"])), np.full(len(ya) - len(base["fit"]), cfg["verified_weight"])]
        return fit_head(Xa, ya, mcfg["pca_components"], mcfg["C"], seed, sample_weight=w)

    def noise(rows, labels):
        v = C.feedback_noise(X[base["fit"]], y[base["fit"]], X[rows], labels, noise_fit, seed=seed)
        return float(v) if np.isfinite(v) else float("inf")

    champ0 = build(np.array([], int), np.array([], int), "v1")
    deployed = dict.fromkeys(POLICIES, champ0)
    rows, labels_all = np.array([], int), np.array([], int)
    out = []
    for t in range(first + 1, cfg["last_bucket"] + 1):
        test = np.nonzero((b == t) & (sp == "test"))[0]
        Xte, yte = X[test], y[test]
        cand = None
        if t - 1 > first:  # period t-1 brought new images: every updating policy buys the same labels
            pool = np.nonzero((b == t - 1) & (sp == "train"))[0]
            lab = np.sort(rng.choice(pool, cfg["n_labels"], replace=False))
            labels = y[lab].copy()
            if noisy:
                flip = rng.random(len(lab)) < cfg["contamination"]
                labels[flip] = 1 - labels[flip]
            hold = np.sort(rng.choice(np.setdiff1d(pool, lab), cfg["m_gate"], replace=False))
            holdout = (X[hold], y[hold])  # the gate's holdout labels are verified: correct
            rows, labels_all = np.r_[rows, lab], np.r_[labels_all, labels]
            cand = build(rows, labels_all, f"cand-{t}")  # refit on the training images plus every label so far
            nz = noise(lab, labels)
            nz_ref = noise(hold, y[hold])
        for k in POLICIES:
            prev = deployed[k]
            bought, changed = 0, False
            if cand is not None and k != "no_update":
                bought = cfg["n_labels"]
                if k == "always_update":
                    ok = True
                else:
                    bought += cfg["m_gate"]
                    if k == "tuned_gate":
                        ok = C.gate(prev, cand, golden, holdout, nz, gcfg)["passed"]
                    elif k == "calibrated_gate":
                        ok = C.gate(prev, cand, golden, holdout, nz - nz_ref, gcfg)["passed"]
                    else:
                        ccfg = {**gcfg, "mode": "certified", "alpha": cfg["alpha"], "seed": seed + t}
                        ok = C.gate(prev, cand, golden, holdout, 0.0, ccfg)["passed"]
                if ok and cand is not prev:
                    deployed[k], changed = cand, True
            m = deployed[k]
            pred = m.proba(Xte) >= m.threshold
            ba = float(balanced_accuracy_score(yte, pred))
            ba_prev = float(balanced_accuracy_score(yte, prev.proba(Xte) >= prev.threshold))
            harmful = bool(changed and ba < ba_prev - cfg["harm_margin"])
            err = float(np.mean(pred != yte))
            cost = (
                cfg["horizon_items"] * err * costs["decision_error"]
                + bought * costs["verified_label"]
                + harmful * costs["harmful_update"]
            )
            out.append(
                {
                    "seed": seed,
                    "target": target,
                    "noisy": noisy,
                    "start": start,
                    "period": t,
                    "policy": k,
                    "ba": round(ba, 4),
                    "err": round(err, 4),
                    "labels": bought,
                    "updated": changed,
                    "harmful": harmful,
                    "cost": round(cost, 2),
                }
            )
    return out


def run(classes, seeds, sub: str) -> None:
    p = frozen_params(load_params())
    cfg = {**p["amendment19"], **p["amendment26"]}
    man, X = load_data()
    d = path("results", "amendment26", sub, "x").parent
    d.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        for target in classes:  # one file per class and seed, written as soon as it is done
            rows = []
            for start in cfg["starts"]:
                for noisy in (False, True):
                    rows += unit(p, man, X, target, seed, noisy, cfg, start)
                    print(seed, target, start, noisy, flush=True)
            pd.DataFrame(rows).to_csv(d / f"{target}_{seed}.csv", index=False)


def load(sub: str) -> pd.DataFrame:
    fs = sorted(path("results", "amendment26", sub, "x").parent.glob("*.csv"))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def summarise(df: pd.DataFrame) -> dict:
    g = (
        df.groupby(["seed", "target", "policy"])
        .agg(
            cost=("cost", "sum"),
            ba=("ba", "mean"),
            harmful=("harmful", "sum"),
            updates=("updated", "sum"),
            labels=("labels", "sum"),
        )
        .reset_index()
    )
    return {
        k: {m: round(float(v[m].mean()), 4) for m in ("cost", "ba", "harmful", "updates", "labels")}
        for k, v in g.groupby("policy")
    }


def main(sub: str = "runs") -> None:
    from scipy import stats

    a = load_params()["amendment26"]
    seeds = a["seeds"] if sub == "runs" else a["design_seeds"]
    classes = a["test_classes"] if sub == "runs" else a["design_classes"]
    df = load(sub)
    res: dict = {"declared_in": "docs/AMENDMENT_26.md", "seeds": seeds, "classes": classes, "n_rows": 0}
    if len(df):
        df = df[df.seed.isin(seeds) & df.target.isin(classes)]
        res["n_rows"] = int(len(df))
        df["cond"] = df.start + "/" + np.where(df.noisy, "noisy", "clean")
        res["by_condition"] = {c: summarise(g) for c, g in df.groupby("cond")}
        res["ba_by_period"] = {
            c: {
                int(t): {k: round(float(v.ba.mean()), 4) for k, v in h.groupby("policy")}
                for t, h in g.groupby("period")
            }
            for c, g in df.groupby("cond")
        }
        fam = []
        for cond, metric, a_, b_, sign in DECLARED:
            g = df[df.cond == cond]
            agg = {"cost": "sum", "ba": "mean", "harmful": "sum"}[metric]
            per = (
                g.groupby(["seed", "target", "policy"])[metric]
                .agg(agg)
                .groupby(["seed", "policy"])
                .mean()
                .unstack("policy")
            )
            d = (per[a_] - per[b_]).to_numpy()
            pv = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
            fam.append(
                {
                    "condition": cond,
                    "metric": metric,
                    "a": a_,
                    "b": b_,
                    "predicted_sign": sign,
                    "mean_diff_per_seed": round(float(d.mean()), 4),
                    "seeds_a_higher": int((d > 0).sum()),
                    "n_seeds": len(d),
                    "p_value": pv,
                }
            )
        for r, pa in zip(fam, holm([r["p_value"] for r in fam]), strict=True):
            r["p_holm"] = pa
            r["as_predicted"] = bool(pa < 0.05 and np.sign(r["mean_diff_per_seed"]) == r["predicted_sign"])
        res["family_Y"] = fam
        res["supported"] = all(r["as_predicted"] for r in fam) if fam else None
    name = "analysis.json" if sub == "runs" else "design.json"
    path("results", "amendment26", name).write_text(json.dumps(res, indent=2))
    if len(df) and sub == "runs":
        path("docs", "RESULTS_AMENDMENT_26.md").write_text(report(res))
    print(json.dumps({k: res.get(k) for k in ("n_rows", "clean", "noisy", "family_Y", "supported")}, indent=1))


NAMES = {
    "no_update": "No update",
    "always_update": "Update every period",
    "tuned_gate": "ShiftGuard gate (tuned)",
    "calibrated_gate": "Calibrated gate (A21)",
    "certified_gate": "Certified gate (A23)",
}


def report(res: dict) -> str:
    L = [
        "# Amendment 26 results (generated by `python -m shiftguard.clearstream`)",
        "",
        f"Declared in docs/AMENDMENT_26.md before any run on seeds {res['seeds'][0]}-{res['seeds'][-1]}; "
        f"classes {res['classes']}; {res['n_rows']} policy-period rows. Per stream (nine periods, 2005-2014 test "
        "images): total declared cost, mean balanced accuracy, harmful updates, updates and labels bought.",
        "",
    ]
    for c, v in res["by_condition"].items():
        L += [f"## {c}", "", "| Policy | Cost | BA | Harmful | Updates | Labels |", "|---|---|---|---|---|---|"]
        for k in POLICIES:
            m = v[k]
            L.append(
                f"| {NAMES[k]} | {m['cost']:.1f} | {m['ba']:.4f} | {m['harmful']:.2f} | {m['updates']:.2f} | {m['labels']:.0f} |"
            )
        L.append("")
    L += [
        "## Family Y (per-seed means over classes, Wilcoxon, two-sided, Holm)",
        "",
        "| Condition | Metric | Comparison | Predicted | Mean difference per seed | Seeds first higher | Holm p | As predicted |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in res["family_Y"]:
        pred = "higher" if r["predicted_sign"] > 0 else "lower"
        L.append(
            f"| {r['condition']} | {r['metric']} | {r['a']} - {r['b']} | {pred} | {r['mean_diff_per_seed']:.4f} | "
            f"{r['seeds_a_higher']}/{r['n_seeds']} | {r['p_holm']:.3f} | {'yes' if r['as_predicted'] else 'no'} |"
        )
    ok = "supported" if res["supported"] else "not supported"
    L += ["", f"**Declared hypothesis {ok}** (all four as predicted with Holm p < 0.05 needed)."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="analyse")
    ap.add_argument("--classes", nargs="+")
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--sub", default="runs")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.classes, a.seeds, a.sub)
    elif a.cmd == "design-analyse":
        main("design")
    else:
        main()
