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
from functools import partial

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from . import controller as C
from .config import load_params, path
from .model import calibrated_deployable, fit_head
from .simulate import frozen_params
from .stats import holm

POLICIES = ("no_update", "always_update", "tuned_gate", "calibrated_gate", "certified_gate")
# Amendment 27: buy labels only when the nearest-neighbour drift test fires on the new period's images
TRIGGERED = ("drift_only", "drift_gate")
# Amendment 29: also require that the predicted saving covers the labels' price
COST_AWARE = ("cost_gate",)
# Outside-review baselines (exploratory): reject-all, a plain statistical release gate, RAR (Retrain, Alert or
# Rollback, arXiv 2611.02251), CARA-CT (Mahadevan and Mathioudakis, arXiv 2310.04216) over a grid of its
# cumulative threshold, and UPF (Regol et al., ICML 2025), each adapted to priced labels (see _baselines).
CARA_TAUS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
BASELINES = ("reject_all", "stat_gate", "rar", "upf") + tuple(f"cara_{t:g}" for t in CARA_TAUS)


def atc_increase(model, X_src, y_src, X_new) -> float:
    """Average-thresholded-confidence estimate (Garg et al., 2022) of how much the model's error rate rises
    on unlabelled new images: pick the margin |p - threshold| below which the share of source images equals
    the model's source error, then count the share of new images below it. Needs no new labels."""
    ps, pn = model.proba(X_src), model.proba(X_new)
    err_src = float(np.mean((ps >= model.threshold) != y_src))
    ms, mn = np.abs(ps - model.threshold), np.abs(pn - model.threshold)
    t = float(np.quantile(ms, err_src)) if err_src > 0 else 0.0
    return float(np.mean(mn < t)) - err_src


GATED = POLICIES[2:]
# Declared in docs/AMENDMENT_26.md: (condition, metric, a, b, predicted sign of a - b), per-seed means
DECLARED = (
    ("small/clean", "ba", "tuned_gate", "no_update", 1),
    ("small/clean", "ba", "tuned_gate", "always_update", 1),
    ("small/noisy", "harmful", "tuned_gate", "always_update", -1),
    ("full/noisy", "harmful", "tuned_gate", "always_update", -1),
)


def load_data(backbone: str = "dinov2_vits14", dataset: str = "clear10"):
    if dataset == "wcs":  # Amendment 30: WCS camera traps (the iWildCam source), years as periods
        from .wcs import stream_table

        return stream_table(backbone)
    if dataset == "serengeti":  # Amendment 33: Snapshot Serengeti, years as periods (same pipeline)
        from .wcs import stream_table

        return stream_table(backbone, key="serengeti")
    if dataset == "arxiv":  # Amendment 40: arXiv metadata, years as periods, frozen TF-IDF + SVD features
        from .opendata import arxiv_table

        return arxiv_table()
    if dataset == "camit":  # idea search round 4: CaMiT car models, years 2007-2023 as periods
        from .camit import stream_table

        return stream_table()
    if dataset == "fmow":  # Amendment 30: years as periods (src/shiftguard/fmow.py)
        from .fmow import stream_table

        return stream_table(backbone)
    c = load_params()["clear10"]
    man = pd.read_csv(path(c["dir"], "manifest.csv"))
    X = np.load(path(c["dir"], f"{backbone}.npz"))["features"]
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
            cfg.get("backbone", "dinov2_vits14"),
            mcfg,
            seed,
            version,
            sample_weight=w,
            X_base=golden[0],
            y_base=golden[1],
        )

    def noise_fit(Xa, ya):
        w = np.r_[np.ones(len(base["fit"])), np.full(len(ya) - len(base["fit"]), cfg["verified_weight"])]
        return fit_head(
            Xa, ya, mcfg["pca_components"], mcfg["C"], seed, sample_weight=w, kind=mcfg.get("head", "logreg")
        )

    def noise(rows, labels):
        v = C.feedback_noise(X[base["fit"]], y[base["fit"]], X[rows], labels, noise_fit, seed=seed)
        return float(v) if np.isfinite(v) else float("inf")

    champ0 = build(np.array([], int), np.array([], int), "v1")
    triggered = bool(cfg.get("triggered"))
    cost_aware = bool(cfg.get("cost_aware"))
    baselines = bool(cfg.get("baselines"))
    policies = (
        POLICIES
        + (TRIGGERED if triggered else ())
        + (COST_AWARE if cost_aware else ())
        + (BASELINES if baselines else ())
        + tuple(f"rec_{v['name']}" for v in cfg.get("recover", []))
    )
    rstate = {
        f"rec_{v['name']}": {
            "v": v,
            "rng": np.random.default_rng(
                [3232, seed, sorted(man.label.unique()).index(target), int(noisy), int(start == "small"), i]
            ),
            "rows": np.array([], int),
            "labels": np.array([], int),
            "cal": (X[base["cal"]], y[base["cal"]]),
        }
        for i, v in enumerate(cfg.get("recover", []))
    }
    if baselines:
        bstate = _baseline_state(X, y, base, seed, man, target, noisy, start, cfg)
        bstate["rar_pre"] = (X[base["cal"]], y[base["cal"]])
    deployed = dict.fromkeys(policies, champ0)
    rows, labels_all = np.array([], int), np.array([], int)
    if triggered:  # Amendment 27: reference = the first labelled training images, null from its calibration images
        from .drift import NNDriftMonitor

        mon = NNDriftMonitor(alpha=cfg["nn_alpha"], n_boot=cfg["nn_boot"], window_sizes=(cfg["nn_window"],), seed=seed)
        mon.fit(X[base["fit"]], X[base["cal"]])
        rng_d = np.random.default_rng(
            [2727, seed, sorted(man.label.unique()).index(target), int(noisy), int(start == "small")]
        )
        trows, tlabels = np.array([], int), np.array([], int)
    if cost_aware:
        rng_c = np.random.default_rng(
            [2929, seed, sorted(man.label.unique()).index(target), int(noisy), int(start == "small")]
        )
        crows, clabels = np.array([], int), np.array([], int)
        # the saving that pays for one purchase: labels and holdout at the declared price, over one period
        need = (
            (cfg["n_labels"] + cfg["m_gate"])
            * p["costs"]["verified_label"]
            / (cfg["horizon_items"] * p["costs"]["decision_error"])
        )
    out = []
    trace = []  # for the hindsight oracle (exploratory): each period's test images and the labels on offer
    for t in range(first + 1, cfg["last_bucket"] + 1):
        test = np.nonzero((b == t) & (sp == "test"))[0]
        Xte, yte = X[test], y[test]
        cand = None
        if t - 1 > first:  # period t-1 brought new images: every updating policy buys the same labels
            pool = np.nonzero((b == t - cfg.get("pool_lag", 1)) & (sp == "train"))[0]  # lag 0: Idea search T
            if cfg.get("w_diag") or cfg.get("k_diag"):  # idea search round 4, kill tests W and K: served items
                cfg["_next_pool"] = np.nonzero((b == t) & (sp == "train"))[0]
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
        trace.append((t, test, (lab, labels) if cand is not None else None))
        fired, tcand = False, None
        if triggered and cand is not None:  # unlabelled images of the new period only
            win = rng_d.choice(pool, cfg["nn_window"], replace=False)
            fired = bool(mon.check(X[win])["drift"])
            if fired:
                trows, tlabels = np.r_[trows, lab], np.r_[tlabels, labels]
                tcand = build(trows, tlabels, f"tcand-{t}")
        ccand, pred_rise = None, float("nan")
        if cost_aware and fired:  # the drift test fired: is the predicted rise in errors worth the labels?
            new = rng_c.choice(pool, cfg["atc_n"], replace=False)
            pred_rise = atc_increase(deployed["cost_gate"], X[base["cal"]], y[base["cal"]], X[new])
            if pred_rise >= need:
                crows, clabels = np.r_[crows, lab], np.r_[clabels, labels]
                ccand = build(crows, clabels, f"ccand-{t}")
        bdec = (
            _baseline_decide(
                bstate,
                deployed,
                cand,
                t,
                pool if cand is not None else None,
                (lab, labels) if cand is not None else None,
                holdout if cand is not None else None,
                fired,
                build,
                X,
                y,
                cfg,
            )
            if baselines
            else {}
        )
        rdec = (
            {
                k: backoff(
                    st,
                    st["v"],
                    partial(
                        DECIDE[st["v"].get("kind", "a32")],
                        st,
                        deployed[k],
                        t,
                        pool,
                        build,
                        X,
                        y,
                        cfg,
                        p["costs"],
                        noisy,
                    ),
                )
                for k, st in rstate.items()
            }
            if cand is not None
            else {k: (0, None, {}) for k in rstate}
        )
        for k in policies:
            prev = deployed[k]
            bought, changed = 0, False
            extra = {}
            if k in rdec:
                bought, newm, extra = rdec[k]
                if newm is not None and newm is not prev:
                    deployed[k], changed = newm, True
            elif k in bdec:
                bought, newm = bdec[k]
                if newm is not None and newm is not prev:
                    deployed[k], changed = newm, True
            elif k in COST_AWARE:
                if ccand is not None:
                    bought = cfg["n_labels"] + cfg["m_gate"]
                    if C.gate(prev, ccand, golden, holdout, nz, gcfg)["passed"]:
                        deployed[k], changed = ccand, True
            elif k in TRIGGERED:
                if tcand is not None:
                    bought = cfg["n_labels"] + (cfg["m_gate"] if k == "drift_gate" else 0)
                    ok = k == "drift_only" or C.gate(prev, tcand, golden, holdout, nz, gcfg)["passed"]
                    if ok:
                        deployed[k], changed = tcand, True
            elif cand is not None and k != "no_update":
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
            fn, fp = float(np.mean(~pred & (yte == 1))), float(np.mean(pred & (yte == 0)))
            cost = (
                cfg["horizon_items"] * _weighted(err, fn, fp, cfg) * costs["decision_error"]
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
                    "fn": round(fn, 4),
                    "fp": round(fp, 4),
                    "labels": bought,
                    "updated": changed,
                    "harmful": harmful,
                    "cost": round(cost, 2),
                    **({"fired": fired} if triggered else {}),
                    **({"pred_rise": round(pred_rise, 4)} if cost_aware else {}),
                    **extra,
                }
            )
    if cfg.get("oracle"):
        out += _oracle_rows(trace, champ0, build, X, y, cfg, costs, out[0] if out else {})
    return out


def _weighted(err: float, fn: float, fp: float, cfg: dict) -> float:
    """Decision cost per item in units of `decision_error`: the error rate, or, when the configuration
    prices misses and false alarms differently (Amendment 35), miss_weight x misses + fa_weight x false
    alarms (both per item)."""
    wm, wf = cfg.get("miss_weight", 1.0), cfg.get("fa_weight", 1.0)
    return err if wm == wf == 1.0 else wm * fn + wf * fp


def _oracle_rows(trace, champ0, build, X, y, cfg, costs, proto) -> list[dict]:
    """Exploratory positive control (not pre-registered): a hindsight oracle that sees every period's test
    images. At each period with labels on offer it either buys the period's labels (no holdout) and deploys
    a refit on every label it has bought, or keeps its model; it picks the sequence of these choices with
    the lowest total declared cost by exhaustive search. It buys the same labels, wrong ones included, as
    every other policy. Restricted to buy-and-deploy or keep, so the true optimum can only be lower."""
    import itertools

    dec = [i for i, (_, _, offer) in enumerate(trace) if offer is not None]
    K = len(dec)
    models = {}

    def model(mask: int):
        if mask not in models:
            if mask == 0:
                models[mask] = champ0
            else:
                rows = np.concatenate([trace[dec[j]][2][0] for j in range(K) if mask >> j & 1])
                labs = np.concatenate([trace[dec[j]][2][1] for j in range(K) if mask >> j & 1])
                models[mask] = build(rows, labs, f"oracle-{mask}")
        return models[mask]

    perf = {}

    def score(mask: int, i: int):
        if (mask, i) not in perf:
            m, test = model(mask), trace[i][1]
            pred = m.proba(X[test]) >= m.threshold
            yt = y[test]
            perf[(mask, i)] = (
                float(balanced_accuracy_score(yt, pred)),
                _weighted(
                    float(np.mean(pred != yt)), float(np.mean(~pred & (yt == 1))), float(np.mean(pred & (yt == 0))), cfg
                ),
            )
        return perf[(mask, i)]

    best = None
    for choice in itertools.product((0, 1), repeat=K):
        mask, total, rows = 0, 0.0, []
        for i in range(len(trace)):
            bought, changed, prev = 0, False, mask
            if i in dec and choice[dec.index(i)]:
                mask |= 1 << dec.index(i)
                bought, changed = cfg["n_labels"], True
            ba, err = score(mask, i)
            harmful = bool(changed and ba < score(prev, i)[0] - cfg["harm_margin"])
            cost = (
                cfg["horizon_items"] * err * costs["decision_error"]
                + bought * costs["verified_label"]
                + harmful * costs["harmful_update"]
            )
            total += cost
            rows.append((i, ba, err, bought, changed, harmful, cost))
        if best is None or total < best[0] - 1e-9:
            best = (total, rows)
    keep = {k: proto[k] for k in ("seed", "target", "noisy", "start") if k in proto}
    return [
        {
            **keep,
            "period": trace[i][0],
            "policy": "oracle",
            "ba": round(ba, 4),
            "err": round(err, 4),
            "labels": bought,
            "updated": changed,
            "harmful": harmful,
            "cost": round(cost, 2),
        }
        for i, ba, err, bought, changed, harmful, cost in best[1]
    ]


def run(classes, seeds, sub: str, amendment: str = "amendment26") -> None:
    p = frozen_params(load_params())
    cfg = {**p["amendment19"], **p["amendment26"], **p.get(amendment, {})}
    man, X = load_data(cfg.get("backbone", "dinov2_vits14"), cfg.get("dataset", "clear10"))
    d = path("results", amendment, sub, "x").parent
    d.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        for target in classes:  # one file per class and seed, written as soon as it is done
            rows = []
            for start in cfg["starts"]:
                for noisy in (False, True):
                    rows += unit(p, man, X, target, seed, noisy, cfg, start)
                    print(seed, target, start, noisy, flush=True)
            pd.DataFrame(rows).to_csv(d / f"{target}_{seed}.csv", index=False)


def load(sub: str, amendment: str = "amendment26") -> pd.DataFrame:
    fs = sorted(path("results", amendment, sub, "x").parent.glob("*.csv"))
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


def main(sub: str = "runs", amendment: str = "amendment26", declared=None, family: str = "family_Y") -> None:
    from scipy import stats

    declared = DECLARED if declared is None else declared
    P = load_params()
    a = {**P["amendment26"], **P.get(amendment, {})}
    seeds = a["seeds"] if sub == "runs" else a["design_seeds"]
    classes = a["test_classes"] if sub == "runs" else a["design_classes"]
    df = load(sub, amendment)
    n = amendment.removeprefix("amendment")
    res: dict = {"declared_in": f"docs/AMENDMENT_{n}.md", "seeds": seeds, "classes": classes, "n_rows": 0}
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
        if "fired" in df:
            res["fired_share"] = {
                c: round(
                    float(
                        g[g.policy == "drift_gate"].fired.astype(bool).sum()
                        / g[g.policy == "drift_gate"].period.ge(3).sum()
                    ),
                    4,
                )
                for c, g in df.groupby("cond")
            }
        fam = []
        for cond, metric, a_, b_, sign in declared:
            g = df if cond == "all" else df[df.noisy] if cond == "noisy" else df[df.cond == cond]
            agg = {"cost": "sum", "ba": "mean", "harmful": "sum"}[metric]
            per = (
                g.groupby(["seed", "target", "cond", "policy"])[metric]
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
        res[family] = fam
        res["supported"] = all(r["as_predicted"] for r in fam) if fam else None
    name = "analysis.json" if sub == "runs" else "design.json"
    path("results", amendment, name).write_text(json.dumps(res, indent=2))
    if len(df) and sub == "runs":
        path("docs", f"RESULTS_AMENDMENT_{n}.md").write_text(report(res, family, n))
    print(json.dumps({k: res.get(k) for k in ("n_rows", "fired_share", family, "supported")}, indent=1))


NAMES = {
    "no_update": "No update",
    "always_update": "Update every period",
    "tuned_gate": "ShiftGuard gate (tuned)",
    "calibrated_gate": "Calibrated gate (A21)",
    "certified_gate": "Certified gate (A23)",
    "drift_only": "Update when drift fires, no gate",
    "drift_gate": "ShiftGuard: update when drift fires, gated",
    "cost_gate": "ShiftGuard, cost-aware: drift fires and the saving covers the labels",
}


def report(res: dict, family: str = "family_Y", n: str = "26") -> str:
    L = [
        f"# Amendment {n} results (generated by `python -m shiftguard.clearstream{'' if n == '26' else n}`)",
        "",
        f"Declared in docs/AMENDMENT_{n}.md before any run on seeds {res['seeds'][0]}-{res['seeds'][-1]}; "
        f"classes {res['classes']}; {res['n_rows']} policy-period rows. Per stream (nine periods, 2005-2014 test "
        "images): total declared cost, mean balanced accuracy, harmful updates, updates and labels bought.",
        "",
    ]
    for c, v in res["by_condition"].items():
        L += [f"## {c}", "", "| Policy | Cost | BA | Harmful | Updates | Labels |", "|---|---|---|---|---|---|"]
        for k in [k for k in NAMES if k in v]:
            m = v[k]
            L.append(
                f"| {NAMES[k]} | {m['cost']:.1f} | {m['ba']:.4f} | {m['harmful']:.2f} | {m['updates']:.2f} | {m['labels']:.0f} |"
            )
        L.append("")
    L += [
        f"## Family {family.split('_')[1]} (per-seed means over classes, Wilcoxon, two-sided, Holm)",
        "",
        "| Condition | Metric | Comparison | Predicted | Mean difference per seed | Seeds first higher | Holm p | As predicted |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in res[family]:
        pred = "higher" if r["predicted_sign"] > 0 else "lower"
        L.append(
            f"| {r['condition']} | {r['metric']} | {r['a']} - {r['b']} | {pred} | {r['mean_diff_per_seed']:.4f} | "
            f"{r['seeds_a_higher']}/{r['n_seeds']} | {r['p_holm']:.3f} | {'yes' if r['as_predicted'] else 'no'} |"
        )
    ok = "supported" if res["supported"] else "not supported"
    L += ["", f"**Declared hypothesis {ok}** (every test as predicted with Holm p < 0.05 needed)."]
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


def _baseline_state(X, y, base, seed, man, target, noisy, start, cfg) -> dict:
    rng = np.random.default_rng(
        [3131, seed, sorted(man.label.unique()).index(target), int(noisy), int(start == "small")]
    )
    ref = rng.choice(base["fit"], min(cfg["n_labels"], len(base["fit"])), replace=False)
    d2 = ((X[ref[:100], None, :] - X[None, ref[:100], :]) ** 2).sum(-1)
    return {
        "rng": rng,
        "gamma": 1.0 / float(np.median(d2[d2 > 0])),  # RBF scale: inverse of the typical squared distance
        "rar_rows": np.array([], int),
        "rar_labels": np.array([], int),
        "cara_acc": dict.fromkeys(CARA_TAUS, 0.0),
        "cara_ref": dict.fromkeys(CARA_TAUS, (X[ref], y[ref])),  # data the deployed model was trained on
        "upf_hist": [],  # (i, j, zshift, error of the model trained at period i on the labels of period j)
        "upf_models": {},  # period -> model trained then (period 1: the first deployed model)
        "upf_trained_at": None,
        "prev_mean": X[base["fit"]].mean(0),
    }


def _acc(m, Xa, ya) -> float:
    return float(np.mean((m.proba(Xa) >= m.threshold) == ya))


def _baseline_decide(st, deployed, cand, t, pool, offer, holdout, fired, build, X, y, cfg) -> dict:
    """Decisions of the outside-review baselines for period t: {policy: (labels bought, model to deploy or
    None)}. Faithfulness notes (also in docs/RESULTS_BASELINES.md):
    - reject_all and stat_gate see exactly the gated policies' candidate and labels (200 + 120 holdout).
      stat_gate promotes iff an exact one-sided binomial test on the holdout's discordant pairs gives p < 0.05.
    - RAR: retrain only if the drift test fired (gate 1), labels are available (here: it buys the period's
      200 labels; gate 2), and accuracy on them fell at least theta_R = 0.05 below the deployed model's
      accuracy on its calibration images (gate 3); then a canary on 120 bought holdout labels: accuracy no
      worse than the incumbent's minus delta = 0.03 (stage 1) and the discordant-pair z of at least 1
      (stage 2, z_commit default). Traffic splitting, corruption holds and alert costs have no counterpart.
    - CARA-CT needs a labelled batch every period, so it buys the 200 labels every period; relative
      staleness is the RBF-weighted error on the new labels near unlabelled queries of the period minus the
      same on the data the deployed model was trained on; it deploys the refit when the accumulated relative
      staleness reaches tau (one policy per tau; the paper tunes tau offline, here on practice data).
    - UPF also buys the labels every period, records each trained model's error on later labels, fits
      ElasticNetCV on [i, j, j - i, mean shift] and deploys the refit iff its forecast error at t is lower
      than the deployed model's (with constant variance the 95% quantiles compare as the means; the declared
      prices give retraining itself no cost, so alpha = 0). Fewer than 6 observations: it retrains."""
    out = {}
    if offer is None:  # no labels on offer this period: every baseline keeps its model
        return {k: (0, None) for k in BASELINES}
    lab, labels = offer
    n, m = cfg["n_labels"], cfg["m_gate"]
    Xh, yh = holdout
    # reject-all and the plain statistical release gate: the gated policies' candidate and labels
    out["reject_all"] = (n + m, None)
    old_r = (deployed["stat_gate"].proba(Xh) >= deployed["stat_gate"].threshold) == yh
    new_r = (cand.proba(Xh) >= cand.threshold) == yh
    n01, n10 = int(np.sum(new_r & ~old_r)), int(np.sum(~new_r & old_r))
    from scipy.stats import binomtest

    p = binomtest(n01, n01 + n10, 0.5, alternative="greater").pvalue if n01 + n10 else 1.0
    out["stat_gate"] = (n + m, cand if p < 0.05 else None)
    # RAR
    bought, newm = 0, None
    if fired:
        bought = n
        st["rar_rows"], st["rar_labels"] = np.r_[st["rar_rows"], lab], np.r_[st["rar_labels"], labels]
        cur = deployed["rar"]
        a_pre = _acc(cur, *st["rar_pre"]) if "rar_pre" in st else None
        a_cur = _acc(cur, X[lab], labels)
        if a_pre is None or a_pre - a_cur >= 0.05:
            bought += m
            rc = build(st["rar_rows"], st["rar_labels"], f"rar-{t}")
            a_old, a_new = _acc(cur, Xh, yh), _acc(rc, Xh, yh)
            o = (cur.proba(Xh) >= cur.threshold) == yh
            w = (rc.proba(Xh) >= rc.threshold) == yh
            d01, d10 = int(np.sum(w & ~o)), int(np.sum(~w & o))
            z = (d01 - d10) / np.sqrt(d01 + d10) if d01 + d10 else 0.0
            if a_new >= a_old - 0.03 and z >= 1.0:
                newm = rc
    out["rar"] = (bought, newm)
    # CARA-CT over its tau grid: every variant buys the period's labels and shares the refit candidate
    q = st["rng"].choice(pool, min(200, len(pool)), replace=False)

    def psi(model, Xd, yd):
        sim = np.exp(-st["gamma"] * ((X[q][:, None, :] - Xd[None, :, :]) ** 2).sum(-1))
        loss = (model.proba(Xd) >= model.threshold) != yd
        return float((sim * loss[None, :]).mean(1).sum())

    for tau in CARA_TAUS:
        k = f"cara_{tau:g}"
        cur = deployed[k]
        rel = psi(cur, X[lab], labels) - psi(cur, *st["cara_ref"][tau])
        st["cara_acc"][tau] += rel
        if st["cara_acc"][tau] >= tau:
            out[k] = (n, cand)
            st["cara_acc"][tau], st["cara_ref"][tau] = 0.0, (X[lab], labels)
        else:
            out[k] = (n, None)
    # UPF
    zs = float(np.abs(X[pool].mean(0) - st["prev_mean"]).sum())
    st["prev_mean"] = X[pool].mean(0)
    if not st["upf_models"]:  # the first deployed model, trained in period 1
        st["upf_models"][cfg["first_bucket"]] = deployed["upf"]
        st["upf_trained_at"] = cfg["first_bucket"]
    for i, mdl in st["upf_models"].items():
        st["upf_hist"].append((i, t - 1, zs, 1.0 - _acc(mdl, X[lab], labels)))
    st["upf_models"][t] = cand
    newm = cand
    if len(st["upf_hist"]) >= 6:
        from sklearn.linear_model import ElasticNetCV

        H = np.array(st["upf_hist"])
        F = np.c_[H[:, 0], H[:, 1], H[:, 1] - H[:, 0], H[:, 2]]
        reg = ElasticNetCV(cv=3, random_state=0).fit(F, H[:, 3])
        r = st["upf_trained_at"]
        new_e = reg.predict([[t, t, 0.0, zs]])[0]
        keep_e = reg.predict([[r, t, t - r, zs]])[0]
        newm = cand if new_e < keep_e else None
    if newm is not None:
        st["upf_trained_at"] = t
    out["upf"] = (n, newm)
    return out


def _recover_decide(st, current, t, pool, build, X, y, cfg, costs, noisy) -> tuple:
    """Amendment 32 (docs/AMENDMENT_32.md): estimate the recoverable error before deploying.

    1. Buy `s` training labels from the newest period (wrong at the stream's contamination rate when the
       stream is noisy) and refit a candidate on every training label this policy has bought.
    2. On the newest period's remaining unlabelled images, find where the candidate and the deployed model
       disagree (share D). Only there can their error rates differ: on a binary task exactly one of the two
       is right on each disagreement, so the recoverable error is D x (2q - 1), where q is the share of
       disagreements the candidate gets right. D is known without labels.
    3. The saving can be at most D x items per period x periods left, so when that bound is below the price
       of the probe no label is bought. Otherwise label `k` disagreements drawn at random (verified labels)
       and estimate q with an exact one-sided lower bound at level `a`.
    4. Deploy iff the lower bound on the recoverable error is above zero (q_lo > 1/2). The `priced` variant
       deploys only when that lower bound, over the periods left, covers the price of one harmful update,
       and stops buying once the last upper bound over the periods left cannot pay for another probe.
    Returns (labels bought, model to deploy or None, extra columns)."""
    from scipy.stats import beta as _beta

    v, rng = st["v"], st["rng"]
    s, k, a = int(v["s"]), int(v["k"]), float(v["a"])
    price, R = costs["verified_label"], cfg["last_bucket"] - t + 1
    H = cfg["horizon_items"] * costs["decision_error"]
    extra = {"rec_D": float("nan"), "rec_est": float("nan"), "rec_lo": float("nan"), "rec_true": float("nan")}
    if v.get("min_left", 1) > R:
        return 0, None, extra
    if v.get("bound_first") and st.get("last_D") is not None and st["last_D"] * H * R <= (s + k) * price:
        return 0, None, extra  # the last disagreement share already rules out a saving worth the labels
    if v.get("priced") and st.get("last_hi") is not None and st["last_hi"] * H * R <= (s + k) * price:
        return 0, None, extra  # the last upper bound on the recoverable error cannot pay for another probe
    new = np.sort(rng.choice(pool, s, replace=False))
    lab = y[new].copy()
    if noisy:
        flip = rng.random(len(new)) < cfg["contamination"]
        lab[flip] = 1 - lab[flip]
    st["rows"], st["labels"] = np.r_[st["rows"], new], np.r_[st["labels"], lab]
    cand = build(st["rows"], st["labels"], f"rec-{t}")
    U = np.setdiff1d(pool, new)
    pc, pd_ = cand.proba(X[U]) >= cand.threshold, current.proba(X[U]) >= current.threshold
    dis = U[pc != pd_]
    D = len(dis) / len(U)
    st["last_D"] = D
    yt = y[U].astype(bool)
    extra["rec_D"] = round(D, 5)
    extra["rec_true"] = round(float(np.mean(pd_ != yt) - np.mean(pc != yt)), 5)  # for checking the estimate
    st["last_hi"] = D
    if len(dis) == 0 or D * H * R <= k * price:
        return s, None, extra
    probe = rng.choice(dis, min(k, len(dis)), replace=False)
    n = len(probe)
    w = int(np.sum((cand.proba(X[probe]) >= cand.threshold) == y[probe].astype(bool)))
    if n == len(dis):  # every disagreement labelled: the recoverable error on these images is known exactly
        q_lo = q_hi = w / n
    else:
        q_lo = float(_beta.ppf(a, w, n - w + 1)) if w > 0 else 0.0
        q_hi = float(_beta.ppf(1 - a, w + 1, n - w)) if w < n else 1.0
    st["last_hi"] = max(D * (2 * q_hi - 1), 0.0)
    extra["rec_est"], extra["rec_lo"] = round(D * (2 * w / n - 1), 5), round(D * (2 * q_lo - 1), 5)
    if v.get("reuse"):  # the probe's verified labels also train the next candidate
        st["rows"], st["labels"] = np.r_[st["rows"], probe], np.r_[st["labels"], y[probe]]
    lo = D * (2 * q_lo - 1)
    # priced: deploy only when the lower bound on the saving over the periods left covers one harmful update
    ok = lo * H * R >= costs["harmful_update"] if v.get("priced") else q_lo > 0.5
    return s + n, (cand if ok else None), extra


def _k_diag(st, cand, current, build, X, y, cfg, wm, wf, s, t) -> dict:
    """Idea search round 4, kill test K (docs/IDEA_SEARCH.md): the true priced gain on the served period's
    unlabelled items of the usual candidate (every label so far) and of a window candidate (the first
    period's images plus this period's labels only). Diagnostic columns only; no decision uses them."""
    out = {"k_cum": float("nan"), "k_win": float("nan")}
    nxt = cfg.get("_next_pool")
    if nxt is None or len(nxt) == 0 or len(st["rows"]) < s:
        return out
    win = build(st["rows"][-s:], st["labels"][-s:], f"win-{t}")
    yn = y[nxt].astype(bool)
    pd_n = current.proba(X[nxt]) >= current.threshold
    cost_f = wm * np.mean(~pd_n & yn) + wf * np.mean(pd_n & ~yn)
    for key, m in (("k_cum", cand), ("k_win", win)):
        pc = m.proba(X[nxt]) >= m.threshold
        out[key] = round(float(cost_f - (wm * np.mean(~pc & yn) + wf * np.mean(pc & ~yn))), 5)
    return out


def _w_diag(st, cand, current, dis, U, X, y, cfg, wm, wf, t) -> dict:
    """Idea search round 4, kill test W (docs/IDEA_SEARCH.md): estimate the candidate's gain on the period
    about to be served from labels on the period just past, three ways, and record the true gain there.

    unw: the past pool's disagreement share x mean gain per labelled disagreement (what the rule uses);
    dsc: the served period's disagreement share (known without labels) x the same mean gain;
    iw:  the served period's share x an importance-weighted mean gain, the weights from a classifier that
         tells the past pool's disagreements from the served period's (both known without labels).
    The probe is the first 160 of a fixed random order of the past disagreements, drawn with its own
    generator so the rule's own draws are unchanged. Diagnostic columns only; no decision uses them."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    out = {k: float("nan") for k in ("w_true", "w_unw", "w_dsc", "w_iw", "w_ess", "w_dnext")}
    nxt = cfg.get("_next_pool")
    if nxt is None or len(nxt) == 0:
        return out
    pc_n = cand.proba(X[nxt]) >= cand.threshold
    pd_n = current.proba(X[nxt]) >= current.threshold
    yn = y[nxt].astype(bool)
    cost_f = wm * np.mean(~pd_n & yn) + wf * np.mean(pd_n & ~yn)
    cost_g = wm * np.mean(~pc_n & yn) + wf * np.mean(pc_n & ~yn)
    out["w_true"] = round(float(cost_f - cost_g), 5)
    dis_n = nxt[pc_n != pd_n]
    D, Dn = len(dis) / len(U), len(dis_n) / len(nxt)
    out["w_dnext"] = round(Dn, 5)
    rng = np.random.default_rng([4848, int(t), len(dis), len(dis_n)])
    probe = rng.permutation(dis)[:160]
    says = cand.proba(X[probe]) >= cand.threshold
    yo = y[probe].astype(bool)
    val = np.where(says, np.where(yo, wm, -wf), np.where(yo, -wm, wf))  # gain per labelled disagreement
    out["w_unw"] = round(float(D * val.mean()), 5)
    out["w_dsc"] = round(float(Dn * val.mean()), 5)
    if len(dis_n) < 10 or len(dis) < 10:
        return out
    Z = np.vstack([X[dis], X[dis_n]])
    lab = np.r_[np.zeros(len(dis)), np.ones(len(dis_n))]
    Zs = StandardScaler().fit_transform(Z)
    Zp = PCA(n_components=min(32, len(Z) - 1), random_state=0).fit_transform(Zs)
    clf = LogisticRegression(C=1.0, max_iter=2000).fit(Zp, lab)
    pos = {int(i): j for j, i in enumerate(dis)}
    pr = clf.predict_proba(Zp[[pos[int(i)] for i in probe]])[:, 1]
    w = np.clip(pr / np.clip(1 - pr, 1e-6, None), 0, 50) * (len(dis) / len(dis_n))
    if w.sum() <= 0:
        return out
    out["w_iw"] = round(float(Dn * np.sum(w * val) / np.sum(w)), 5)
    out["w_ess"] = round(float(w.sum() ** 2 / np.sum(w**2) / len(w)), 4)
    return out


def _buy_labels(st, t, pool, build, X, y, cfg, noisy, s):
    """Buy `s` training labels from the newest period (wrong at the contamination rate on noisy streams),
    refit a candidate on every label this policy holds, and return it with the pool's unlabelled rest."""
    rng = st["rng"]
    new = np.sort(rng.choice(pool, s, replace=False))
    lab = y[new].copy()
    if noisy:
        flip = rng.random(len(new)) < cfg["contamination"]
        lab[flip] = 1 - lab[flip]
    if cfg.get("update_kind") == "window":  # Amendment 37: refit on this period's labels only
        st["rows"], st["labels"] = new, lab
    else:
        st["rows"], st["labels"] = np.r_[st["rows"], new], np.r_[st["labels"], lab]
    cand = build(st["rows"], st["labels"], f"{st['v']['name']}-{t}")
    return cand, np.setdiff1d(pool, new)


def _decisions(cfg) -> int:
    """Number of periods at which labels are on offer: the stream-level error budget is split over these."""
    return cfg["last_bucket"] - cfg["first_bucket"] - 1


def _buy_decide(st, current, t, pool, build, X, y, cfg, costs, noisy) -> tuple:
    """Amendment 34 (docs/AMENDMENT_34.md): the priced buy rule with a guarantee over the whole stream.

    1. Skip the period (buy nothing) when the last upper bound on the saving, over the periods left,
       cannot pay for the training labels and the smallest probe.
    2. Otherwise buy `s` training labels and refit a candidate. On the newest period's remaining images
       the disagreement share D is known without labels; only there can the error rates differ.
    3. Probe only when D x items x periods left could cover the price of one harmful update (a gain can be
       at most D). Then label disagreements one at a time without replacement, looking at the declared
       schedule 8, 16, 32, ... up to `k`, and bound the per-disagreement gain p+ - p- exactly from the
       finite pool (hypergeometric), at level delta / (periods x looks): with probability at least
       1 - delta every bound in the stream holds at once, whenever the rule stops.
    4. Deploy as soon as the lower bound on the saving over the periods left covers one harmful update;
       stop without deploying as soon as the upper bound cannot. Probe labels also train later candidates.
    Works for any number of classes (both wrong counts zero). Returns (labels, model or None, extra).

    Amendment 35 (cost-weighted): when misses and false alarms are priced differently (miss_weight,
    fa_weight), each disagreement is one of four cells (which model says defect, which is right), each
    with its own value, and each cell's count is bounded the same way (level split over four cells)."""
    from .anytime import gain_bounds, hypergeom_bounds, looks

    v, rng = st["v"], st["rng"]
    s, k, delta = int(v["s"]), int(v["k"]), float(v["delta"])
    price, R = costs["verified_label"], cfg["last_bucket"] - t + 1
    H = cfg["horizon_items"] * costs["decision_error"]
    harm = costs["harmful_update"]
    wm, wf = float(cfg.get("miss_weight", 1.0)), float(cfg.get("fa_weight", 1.0))
    if v.get("symmetric"):  # ablation: the rule ignores the prices of misses and false alarms
        wm = wf = 1.0
    weighted = not (wm == wf == 1.0)
    wmax = max(wm, wf)
    extra = {"rec_D": float("nan"), "rec_est": float("nan"), "rec_lo": float("nan"), "rec_true": float("nan")}
    sched = looks(k)
    level = delta / (_decisions(cfg) * len(sched))
    if st.get("last_hi") is not None and st["last_hi"] * H * R <= (s + sched[0]) * price:
        return 0, None, extra
    cand, U = _buy_labels(st, t, pool, build, X, y, cfg, noisy, s)
    pc, pd_ = cand.proba(X[U]) >= cand.threshold, current.proba(X[U]) >= current.threshold
    dis = U[pc != pd_]
    N = len(dis)
    D = N / len(U)
    yt = y[U].astype(bool)
    extra["rec_D"] = round(D, 5)
    if cfg.get("l_diag"):  # idea search, kill test L: a label-free estimate of the gain (ATC), checked
        Xc, yc = st["cal"]
        e_cur = atc_increase(current, Xc, yc, X[U]) + float(np.mean((current.proba(Xc) >= current.threshold) != yc))
        e_cand = atc_increase(cand, Xc, yc, X[U]) + float(np.mean((cand.proba(Xc) >= cand.threshold) != yc))
        extra["l_est"] = round(e_cur - e_cand, 5)
        extra["l_true"] = round(float(np.mean(pd_ != yt) - np.mean(pc != yt)), 5)
    if weighted:  # true saving per item on the pool, in decision-cost units
        cost_f = wm * np.mean(~pd_ & yt) + wf * np.mean(pd_ & ~yt)
        cost_g = wm * np.mean(~pc & yt) + wf * np.mean(pc & ~yt)
        extra["rec_true"] = round(float(cost_f - cost_g), 5)
    else:
        extra["rec_true"] = round(float(np.mean(pd_ != yt) - np.mean(pc != yt)), 5)
    if cfg.get("w_diag") and N > 0:
        extra.update(_w_diag(st, cand, current, dis, U, X, y, cfg, wm, wf, t))
    if cfg.get("k_diag"):  # idea search round 4, kill test K: a second candidate from this period's labels only
        extra.update(_k_diag(st, cand, current, build, X, y, cfg, wm, wf, s, t))
    st["last_hi"] = D * wmax
    if N == 0 or D * wmax * H * R < harm:
        return s, None, extra
    if v.get("check") == "discern":  # Amendment 43: DISCERN's check inside the buy, stop and deploy rule
        return _discern_check(st, v, cand, current, dis, N, D, X, y, cfg, wm, wf, H, R, harm, s, extra)
    kappa = v.get("kappa")
    if kappa is not None:  # Amendment 39: no fixed cap; the schedule runs to every disagreement and is fixed
        sched = looks(N)  # before any label is seen (N is known without labels), so the union bound holds
        level = delta / (_decisions(cfg) * len(sched))
    order = rng.permutation(dis)[: N if kappa is not None else min(k, N)]
    yo = y[order].astype(bool)
    says = cand.proba(X[order]) >= cand.threshold  # on a disagreement the deployed model says the opposite
    says_all = cand.proba(X[dis]) >= cand.threshold  # every disagreement's group, known without labels
    right_c = says == yo
    # cells (weighted): candidate says defect and is right (+wm), says defect and is wrong (-wf),
    # says good and is right (+wf), says good and is wrong (-wm)
    cells = [(says & yo, wm), (says & ~yo, -wf), (~says & ~yo, wf), (~says & yo, -wm)]
    n_used, ok = 0, False
    harm_d = harm * float(v.get("harm_mult", 1.0))  # Amendment 47: a higher bar for deploying
    if v.get("ba_guard"):  # Amendment 47: defects and good items in the pool, from this period's bought labels
        new_lab = st["labels"][-s:]
        prev = (float(np.sum(new_lab)) + 1.0) / (len(new_lab) + 2.0)
        P_hat, N_hat = max(prev * len(U), 1.0), max((1.0 - prev) * len(U), 1.0)
    for n in [m for m in sched if m < len(order)] + [len(order)]:
        n_used = n
        ba_ok = True
        if weighted and v.get("strat"):  # Amendment 43: two counts, one per group known without labels
            lo_sum = hi_sum = 0.0
            r_low, n_grp = {}, {}
            for grp, val_right, val_wrong in ((says, wm, -wf), (~says, wf, -wm)):
                Ng = int(np.sum(says_all == (grp is says)))  # group size on all N disagreements
                n_grp[grp is says] = Ng
                ng = int(np.sum(grp[:n]))
                if Ng == 0:
                    r_low[grp is says] = 0
                    continue
                r = int(np.sum((grp & (says == yo))[:n]))  # right in this group among the first n
                r_lo, r_hi = hypergeom_bounds(Ng, ng, r, level / 2) if ng else (0, Ng)
                r_low[grp is says] = r_lo
                lo_sum += val_right * r_lo + val_wrong * (Ng - r_lo)
                hi_sum += val_right * r_hi + val_wrong * (Ng - r_hi)
            lo, hi = lo_sum / N, hi_sum / N
            if v.get("ba_guard"):  # lower bound on the change in balanced accuracy, from the same two counts
                rd, rg = r_low[True], r_low[False]  # caught defects, and correctly passed good items
                d_tpr = (rd - (n_grp[False] - rg)) / P_hat  # caught minus newly missed defects
                d_tnr = (rg - (n_grp[True] - rd)) / N_hat  # fixed minus new false alarms
                ba_lo = 0.5 * (d_tpr + d_tnr)
                extra["rec_ba_lo"] = round(ba_lo, 5)
                ba_ok = ba_lo >= -cfg["harm_margin"]
            est = sum(val * float(np.mean(mask[:n])) for mask, val in cells)
        elif weighted:
            lo_sum = hi_sum = 0.0
            for mask, val in cells:
                c_lo, c_hi = hypergeom_bounds(N, n, int(np.sum(mask[:n])), level / 4)
                lo_sum += val * (c_lo if val > 0 else c_hi)
                hi_sum += val * (c_hi if val > 0 else c_lo)
            lo, hi = lo_sum / N, hi_sum / N
            est = sum(val * float(np.mean(mask[:n])) for mask, val in cells)
        else:
            wins = int(np.sum(right_c[:n]))
            lo, hi = gain_bounds(N, n, wins, n - wins, level)
            est = 2 * wins / n - 1
        extra["rec_est"], extra["rec_lo"] = round(D * est, 5), round(D * lo, 5)
        st["last_hi"] = max(D * hi, 0.0)
        if ba_ok and (D * lo * H * R >= harm_d or (v.get("deploy_at") == "gain" and D * lo > 0)):  # A44, A47
            ok = True
            break
        if D * hi * H * R < harm_d:
            break
        if kappa is not None:  # priced stopping: go on only if the best case still pays for the next labels
            nxt = next((m for m in sched if m > n), None)
            if nxt is not None and D * hi * H * R - harm_d < kappa * (nxt - n) * price:
                break
    probe = order[:n_used]
    if v.get("reuse", True):
        st["rows"], st["labels"] = np.r_[st["rows"], probe], np.r_[st["labels"], y[probe]]
    return s + n_used, (cand if ok else None), extra


def _discern_check(st, v, cand, current, dis, N, D, X, y, cfg, wm, wf, H, R, harm, s, extra) -> tuple:
    """Amendment 43: the check of DISCERN (Balachandran, arXiv 2609.17560; predictable plug-in empirical-
    Bernstein confidence sequence on the price-weighted loss difference, disagreements drawn with
    replacement, a repeat free), with Amendment 34's decisions: deploy when the lower bound on the saving
    over the periods left covers one harmful update, stop when the upper bound cannot, or at k distinct
    labels. Anytime-valid, so the level is delta / periods, with no looks to split over."""
    from .anytime import PrPlEB

    rng, k = st["rng"], int(v["k"])
    B = max(wm, wf)
    cs, seen, ok = PrPlEB(float(v["delta"]) / _decisions(cfg)), {}, False
    while True:
        i = int(dis[rng.integers(N)])
        if i not in seen:
            if len(seen) >= k:
                break
            says = bool(cand.proba(X[i : i + 1])[0] >= cand.threshold)
            seen[i] = _loss_diff(says, bool(y[i]), wm, wf)
        lo, hi = cs.update((seen[i] + B) / (2 * B))
        g_lo, g_hi = D * (B - 2 * B * hi), D * (B - 2 * B * lo)  # saving per item: minus the loss difference
        if len(seen) == N:
            g = -D * float(np.mean(list(seen.values())))
            g_lo = g_hi = g
        extra["rec_lo"] = round(g_lo, 5)
        st["last_hi"] = max(g_hi, 0.0)
        if g_lo * H * R >= harm:
            ok = True
            break
        if g_hi * H * R < harm or len(seen) == N:
            break
    labelled = np.array(sorted(seen), int)
    st["rows"], st["labels"] = np.r_[st["rows"], labelled], np.r_[st["labels"], y[labelled]]
    return s + len(seen), (cand if ok else None), extra


def _gate_weights(v: dict, cfg: dict) -> tuple[float, float]:
    """Amendment 41: a gate told the prices judges the loss at miss_weight / fa_weight; otherwise 0/1."""
    if v.get("weighted"):
        return float(cfg.get("miss_weight", 1.0)), float(cfg.get("fa_weight", 1.0))
    return 1.0, 1.0


def _loss_diff(cand_says_pos: bool, truth: bool, wm: float, wf: float) -> float:
    """loss(candidate) - loss(deployed) on a disagreement (the deployed model says the opposite)."""
    if cand_says_pos:
        return -wm if truth else wf  # deployed missed it / candidate raised a false alarm
    return -wf if not truth else wm  # deployed raised a false alarm / candidate missed it


def _discern_decide(st, current, t, pool, build, X, y, cfg, costs, noisy) -> tuple:
    """DISCERN (Balachandran, arXiv 2609.17560) as a promotion gate on a candidate refitted every period.
    Tier 0: SAFE(eps) with no labels when B x D < eps (B = 1 for 0/1 loss; D is exact on the pool).
    Tier 1: label disagreements drawn with replacement (a repeat costs nothing), keep the predictable
    plug-in empirical-Bernstein confidence sequence for the per-disagreement loss difference, and stop at
    SAFE(eps) (upper end of D x interval below eps) or REGRESSION (lower end above 0), or when `k`
    distinct items are labelled or all disagreements are (then the pool's loss difference is exact).
    Promote on SAFE. Level delta over the stream, split evenly over the periods (its Proposition 12)."""
    from .anytime import PrPlEB

    v, rng = st["v"], st["rng"]
    s, k, eps = int(v["s"]), int(v["k"]), float(v["eps"])
    level = float(v["delta"]) / _decisions(cfg)
    cand, U = _buy_labels(st, t, pool, build, X, y, cfg, noisy, s)
    pc, pd_ = cand.proba(X[U]) >= cand.threshold, current.proba(X[U]) >= current.threshold
    dis = U[pc != pd_]
    N, D = len(dis), len(dis) / len(U)
    extra = {"rec_D": round(D, 5)}
    wm, wf = _gate_weights(v, cfg)
    B = max(wm, wf)
    if B * D < eps:  # Tier 0
        return s, cand, extra
    cs, seen, safe = PrPlEB(level), {}, None
    while safe is None:
        i = int(dis[rng.integers(N)])
        if i not in seen:
            if len(seen) >= k:
                break
            j = int(np.searchsorted(U, i))
            seen[i] = _loss_diff(bool(pc[j]), bool(y[i]), wm, wf)
        lo, hi = cs.update((seen[i] + B) / (2 * B))  # loss(candidate) - loss(deployed) in [-B, B] -> [0, 1]
        if len(seen) == N:
            delta_exact = D * float(np.mean(list(seen.values())))
            safe = delta_exact < eps
        elif D * (2 * B * hi - B) < eps:
            safe = True
        elif D * (2 * B * lo - B) > 0:
            safe = False
    labelled = np.array(sorted(seen), int)
    if v.get("reuse", True):  # idea search round 4, kill test V: "reuse: false" keeps check labels out of training
        st["rows"], st["labels"] = np.r_[st["rows"], labelled], np.r_[st["labels"], y[labelled]]
    return s + len(seen), (cand if safe else None), extra


def _easeml_decide(st, current, t, pool, build, X, y, cfg, costs, noisy) -> tuple:
    """ease.ml/ci (Renggli et al., MLSys 2019), condition `n - o > 0 +/- tol` in fp-free mode, on a
    candidate refitted every period. Active labelling: only the disagreements need labels; Hoeffding on
    the per-disagreement difference in [-1, 1] gives m = 2 D^2 ln(2 / delta') / tol^2 labels for half-width
    tol on n - o, with delta' = delta / periods (non-adaptive union over the commits). Labels are drawn
    without replacement; m >= the number of disagreements means all are labelled and n - o is exact.
    Pass (promote) iff the estimate minus tol is above 0."""
    v, rng = st["v"], st["rng"]
    s, tol, delta = int(v["s"]), float(v["tol"]), float(v["delta"]) / _decisions(cfg)
    cand, U = _buy_labels(st, t, pool, build, X, y, cfg, noisy, s)
    pc, pd_ = cand.proba(X[U]) >= cand.threshold, current.proba(X[U]) >= current.threshold
    dis = U[pc != pd_]
    N, D = len(dis), len(dis) / len(U)
    extra = {"rec_D": round(D, 5)}
    if N == 0:
        return s, None, extra
    wm, wf = _gate_weights(v, cfg)
    B = max(wm, wf)
    m = int(np.ceil(2 * (B * D) ** 2 * np.log(2 / delta) / tol**2))
    probe = rng.permutation(dis)[: min(m, N)]
    says = cand.proba(X[probe]) >= cand.threshold
    gain = [-_loss_diff(bool(a), bool(b), wm, wf) for a, b in zip(says, y[probe].astype(bool), strict=True)]
    est = D * float(np.mean(gain))  # n - o at the prices (with 0/1 loss: accuracy difference)
    passed = est - (0.0 if len(probe) == N else tol) > 0
    st["rows"], st["labels"] = np.r_[st["rows"], probe], np.r_[st["labels"], y[probe]]
    return s + len(probe), (cand if passed else None), extra


def backoff(st: dict, v: dict, decide):
    """Amendment 42 (docs/AMENDMENT_42.md): after a check that ends without a deployment, wait before
    buying again. With j checks in a row that did not deploy, skip 2^(j-1) - 1 periods ("double") or
    j - 1 periods ("linear"); a deployment resets j. Buying is free to schedule: the guarantee is about
    deployments, which still pass the same check."""
    mode = v.get("backoff")
    if not mode:
        return decide()
    if st.get("skip_left", 0) > 0:
        st["skip_left"] -= 1
        nan = float("nan")
        return 0, None, {"rec_D": nan, "rec_est": nan, "rec_lo": nan, "rec_true": nan}
    out = decide()
    if out[0] == 0:  # the rule skipped by itself
        return out
    j = 0 if out[1] is not None else st.get("misses", 0) + 1
    st["misses"] = j
    st["skip_left"] = 0 if j == 0 else (2 ** (j - 1) - 1 if mode == "double" else j - 1)
    return out


DECIDE = {"a32": _recover_decide, "buy": _buy_decide, "discern": _discern_decide, "easeml": _easeml_decide}
