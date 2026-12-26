"""Amendment 36 (docs/AMENDMENT_36.md): the buy rule on many-class decisions.

Every earlier stream asked a two-way question (one label against the rest). Here the deployed model
names one of all the stream's labels (CLEAR-10: eleven; the camera traps and Snapshot Serengeti: their
ten sampled labels). The rule is Amendment 34's, frozen: on a disagreement the candidate is right, the
deployed model is right, or both are wrong, and only the first two change the error, so the same exact
finite-pool bounds apply (`anytime.gain_bounds`). Policies: never updating, updating every period,
the plain statistical gate, DISCERN, ease.ml/ci, the rule and the hindsight oracle, at the declared
prices (an error 1 per item, 1,600 items per period, a label 0.1, a harmful update 25; harmful = the
balanced accuracy over all labels falls by more than a point on the next period's test images).

  python -m shiftguard.mcstream run --base amendment29 --seeds 100 --sub design
"""

from __future__ import annotations

import argparse
import itertools
from functools import partial

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from . import clearstream as cs
from .anytime import PrPlEB, gain_bounds, looks
from .config import load_params, path
from .model import fit_head
from .simulate import frozen_params

AMD = "amendment36"
POLICIES = ("no_update", "always_update", "stat_gate", "buy", "discern", "easeml")


def unit(p, man, X, seed: int, noisy: bool, cfg: dict, start: str = "full") -> list[dict]:
    labels_all = sorted(man.label.unique())
    y = man.label.map({v: i for i, v in enumerate(labels_all)}).to_numpy()
    K = len(labels_all)
    b, sp = man.bucket.to_numpy(), man.split.to_numpy()
    rng = np.random.default_rng([3636, seed, int(noisy), int(start == "small")])
    first, last = cfg["first_bucket"], cfg["last_bucket"]
    base = np.nonzero((b == first) & (sp == "train"))[0]
    if start == "small":
        base = np.sort(rng.choice(base, cfg["small_start"]["fit"] * 2, replace=False))  # 400 images
    else:
        base = np.sort(rng.choice(base, int(round(0.6 * len(base))), replace=False))
    mcfg, costs = p["model"], p["costs"]
    H = cfg["horizon_items"] * costs["decision_error"]
    price, harm = costs["verified_label"], costs["harmful_update"]
    rec = load_params()["amendment34"]["chosen"]
    others = {v["name"]: v for v in load_params()["amendment34"]["others"]}
    J = last - first - 1

    def build(rows, labs):
        Xtr = np.vstack([X[base], X[rows]]) if len(rows) else X[base]
        ytr = np.r_[y[base], labs]
        w = np.r_[np.ones(len(base)), np.full(len(labs), cfg["verified_weight"])]
        return fit_head(Xtr, ytr, mcfg["pca_components"], mcfg["C"], seed, sample_weight=w)

    def corrupt(lab, r):
        lab = lab.copy()
        if noisy:
            flip = r.random(len(lab)) < cfg["contamination"]
            lab[flip] = (lab[flip] + r.integers(1, K, int(flip.sum()))) % K  # a wrong label, uniformly
        return lab

    champ0 = build(np.array([], int), np.array([], int))
    extra_v = {f"buy_{v['name']}": v for v in cfg.get("buy_variants", [])}  # Amendment 39: more rule variants
    policies = POLICIES + tuple(extra_v)
    deployed = dict.fromkeys(policies, champ0)
    st = {
        k: {"rows": np.array([], int), "labs": np.array([], int), "rng": np.random.default_rng([3637, seed, i])}
        for i, k in enumerate(policies)
    }
    shared_rows, shared_labs = np.array([], int), np.array([], int)
    out, trace = [], []
    preds = {}

    def pred(m, idx):
        key = (m, int(idx[0]), len(idx))  # the key holds the model, so its id is never reused
        if key not in preds:
            preds[key] = m.predict(X[idx])
        return preds[key]

    for t in range(first + 1, last + 1):
        test = np.nonzero((b == t) & (sp == "test"))[0]
        R = last - t + 1
        dec, offer = {}, None
        if t - 1 > first:
            pool = np.nonzero((b == t - 1) & (sp == "train"))[0]
            lab = np.sort(rng.choice(pool, cfg["n_labels"], replace=False))
            labs = corrupt(y[lab], rng)
            hold = np.sort(rng.choice(np.setdiff1d(pool, lab), cfg["m_gate"], replace=False))
            offer = (lab, labs)
            shared_rows, shared_labs = np.r_[shared_rows, lab], np.r_[shared_labs, labs]
            cand = build(shared_rows, shared_labs)
            dec["always_update"] = (cfg["n_labels"], cand)
            o = pred(deployed["stat_gate"], hold) == y[hold]
            n_ = pred(cand, hold) == y[hold]
            n01, n10 = int(np.sum(n_ & ~o)), int(np.sum(~n_ & o))
            from scipy.stats import binomtest

            pv = binomtest(n01, n01 + n10, 0.5, alternative="greater").pvalue if n01 + n10 else 1.0
            dec["stat_gate"] = (cfg["n_labels"] + cfg["m_gate"], cand if pv < 0.05 else None)
            for k in ("buy", "discern", "easeml", *extra_v):
                vk = (
                    {v_["name"]: v_ for v_ in cfg.get("buy_variants", [])}.get(k[4:], {})
                    if k.startswith("buy_")
                    else {}
                )
                dec[k] = cs.backoff(
                    st[k],
                    vk,
                    partial(
                        _decide,
                        k,
                        st[k],
                        deployed[k],
                        pool,
                        build,
                        corrupt,
                        X,
                        y,
                        cfg,
                        rec,
                        others,
                        H,
                        R,
                        J,
                        price,
                        harm,
                    ),
                )
        trace.append((t, test, offer))
        for k in policies:
            prev = deployed[k]
            bought, newm, extra = 0, None, {}
            if k in dec:
                d = dec[k]
                bought, newm = d[0], d[1]
                extra = d[2] if len(d) > 2 else {}
            changed = newm is not None and newm is not prev
            if changed:
                deployed[k] = newm
            m = deployed[k]
            pr = pred(m, test)
            ba = float(balanced_accuracy_score(y[test], pr))
            ba_prev = float(balanced_accuracy_score(y[test], pred(prev, test)))
            harmful = bool(changed and ba < ba_prev - cfg["harm_margin"])
            err = float(np.mean(pr != y[test]))
            out.append(
                {
                    "seed": seed,
                    "noisy": noisy,
                    "start": start,
                    "period": t,
                    "policy": k,
                    "ba": round(ba, 4),
                    "err": round(err, 4),
                    "labels": bought,
                    "updated": changed,
                    "harmful": harmful,
                    "cost": round(H * err + bought * price + harmful * harm, 2),
                    **extra,
                }
            )
    out += _oracle(trace, champ0, build, pred, y, cfg, H, price, harm, out[0])
    return out


def _decide(k, s, current, pool, build, corrupt, X, y, cfg, rec, others, H, R, J, price, harm):
    """One period's decision of the buy rule, DISCERN or ease.ml/ci on a many-class head."""
    rng = s["rng"]
    if k.startswith("buy_"):  # a variant of the rule (Amendment 39)
        v = {v_["name"]: v_ for v_ in cfg["buy_variants"]}[k[4:]]
        k = "buy"
    else:
        v = rec if k == "buy" else others[k]
    sz = int(v["s"])
    extra = {"rec_D": np.nan, "rec_est": np.nan, "rec_lo": np.nan, "rec_true": np.nan} if k == "buy" else {}
    if k == "buy":
        sched = looks(int(v["k"]))
        if s.get("last_hi") is not None and s["last_hi"] * H * R <= (sz + sched[0]) * price:
            return (0, None, extra)
    new = np.sort(rng.choice(pool, sz, replace=False))
    s["rows"], s["labs"] = np.r_[s["rows"], new], np.r_[s["labs"], corrupt(y[new], rng)]
    cand = build(s["rows"], s["labs"])
    U = np.setdiff1d(pool, new)
    pc, pd_ = cand.predict(X[U]), current.predict(X[U])
    dmask = pc != pd_
    dis, N, D = U[dmask], int(dmask.sum()), float(dmask.mean())
    cr, fr = (pc == y[U])[dmask], (pd_ == y[U])[dmask]  # candidate right / deployed right, on disagreements
    if k == "buy":
        extra["rec_D"] = round(D, 5)
        extra["rec_true"] = round(float(np.mean(pd_ != y[U]) - np.mean(pc != y[U])), 5)
        s["last_hi"] = D
        if N == 0 or D * H * R < harm:
            return (sz, None, extra)
        level = float(v["delta"]) / (J * len(sched))
        kappa = v.get("kappa")
        if kappa is not None:  # Amendment 39: priced stopping, schedule to every disagreement
            sched = looks(N)
            level = float(v["delta"]) / (J * len(sched))
        order = rng.permutation(N)[: N if kappa is not None else min(int(v["k"]), N)]
        n_used, ok = 0, False
        for n in [m for m in sched if m < len(order)] + [len(order)]:
            n_used = n
            w, l_ = int(cr[order[:n]].sum()), int(fr[order[:n]].sum())
            lo, hi = gain_bounds(N, n, w, l_, level)
            extra["rec_est"], extra["rec_lo"] = round(D * (w - l_) / n, 5), round(D * lo, 5)
            s["last_hi"] = max(D * hi, 0.0)
            if D * lo * H * R >= harm:
                ok = True
                break
            if D * hi * H * R < harm:
                break
            if kappa is not None:
                nxt = next((m for m in sched if m > n), None)
                if nxt is not None and D * hi * H * R - harm < kappa * (nxt - n) * price:
                    break
        probe = dis[order[:n_used]]
        s["rows"], s["labs"] = np.r_[s["rows"], probe], np.r_[s["labs"], y[probe]]
        return (sz + n_used, cand if ok else None, extra)
    if k == "discern":
        eps, lev = float(v["eps"]), float(v["delta"]) / J
        if D < eps:
            return (sz, cand)
        cs_, seen, safe = PrPlEB(lev), {}, None
        while safe is None:
            i = int(rng.integers(N))
            if i not in seen:
                if len(seen) >= int(v["k"]):
                    break
                seen[i] = float(int(fr[i]) - int(cr[i]))  # loss(candidate) - loss(deployed)
            lo, hi = cs_.update((seen[i] + 1) / 2)
            if len(seen) == N:
                safe = D * float(np.mean(list(seen.values()))) < eps
            elif D * (2 * hi - 1) < eps:
                safe = True
            elif D * (2 * lo - 1) > 0:
                safe = False
        lab_idx = dis[np.array(sorted(seen), int)]
        s["rows"], s["labs"] = np.r_[s["rows"], lab_idx], np.r_[s["labs"], y[lab_idx]]
        return (sz + len(seen), cand if safe else None)
    # ease.ml/ci
    if N == 0:
        return (sz, None)
    tol, lev = float(v["tol"]), float(v["delta"]) / J
    m = int(np.ceil(2 * D**2 * np.log(2 / lev) / tol**2))
    order = rng.permutation(N)[: min(m, N)]
    est = D * float(np.mean(cr[order].astype(int) - fr[order].astype(int)))
    passed = est - (0.0 if len(order) == N else tol) > 0
    lab_idx = dis[order]
    s["rows"], s["labs"] = np.r_[s["rows"], lab_idx], np.r_[s["labs"], y[lab_idx]]
    return (sz + len(order), cand if passed else None)


def _oracle(trace, champ0, build, pred, y, cfg, H, price, harm, proto) -> list[dict]:
    """Exhaustive hindsight oracle over buy-the-offered-labels-and-deploy or keep (as clearstream's)."""
    dec = [i for i, (_, _, o) in enumerate(trace) if o is not None]
    K = len(dec)
    models, perf = {}, {}

    def model(mask):
        if mask not in models:
            if mask == 0:
                models[mask] = champ0
            else:
                js = [j for j in range(K) if mask >> j & 1]
                models[mask] = build(
                    np.concatenate([trace[dec[j]][2][0] for j in js]), np.concatenate([trace[dec[j]][2][1] for j in js])
                )
        return models[mask]

    def score(mask, i):
        if (mask, i) not in perf:
            test = trace[i][1]
            pr = pred(model(mask), test)
            perf[(mask, i)] = (float(balanced_accuracy_score(y[test], pr)), float(np.mean(pr != y[test])))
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
            cost = H * err + bought * price + harmful * harm
            total += cost
            rows.append((i, ba, err, bought, changed, harmful, cost))
        if best is None or total < best[0] - 1e-9:
            best = (total, rows)
    keep = {k: proto[k] for k in ("seed", "noisy", "start")}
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


def run(base: str, seeds, sub: str) -> None:
    p = frozen_params(load_params())
    cfg = {**p["amendment19"], **p["amendment26"], **p[base]}
    if sub.endswith(("39", "42")):  # Amendment 39 / 42 variants beside Amendment 34's rule
        b = load_params()["amendment39" if sub.endswith("39") else "amendment42"]
        cfg["buy_variants"] = b["design_grid"] if sub.startswith("design") else [b["chosen"]]
    man, X = cs.load_data(cfg.get("backbone", "dinov2_vits14"), cfg.get("dataset", "clear10"))
    d = path("results", AMD, base, sub, "x").parent
    d.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        rows = []
        for start in cfg["starts"]:
            for noisy in (False, True):
                rows += unit(p, man, X, seed, noisy, cfg, start)
                print(seed, start, noisy, flush=True)
        pd.DataFrame(rows).to_csv(d / f"all_{seed}.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--base", default="amendment29")
    ap.add_argument("--seeds", nargs="+", type=int, default=[])
    ap.add_argument("--sub", default="runs")
    a = ap.parse_args()
    run(a.base, a.seeds, a.sub)
