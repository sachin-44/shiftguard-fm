"""Amendment 19 (docs/AMENDMENT_19.md): a risk-tiered gate.

Amendment 18 found, against us, that a refit on clean verified labels was cheaper WITHOUT the gate: the
gate's 120 extra labels (and the good candidates it blocked) cost more than the harm it prevented. The
gate earned its labels only on risky candidates. This amendment tests a gate that spends labels only
where the risk is: a candidate trained on verified labels whose cross-validated label-noise estimate
(computed from the labels it already has, no extra labels) is at most tau is deployed directly; every
other candidate (noisy labels, or label-free pseudo-labels) goes through the full gate.

Three candidate sources per seed, backbone and shift: `clean` (refit on 200 correctly verified images),
`noisy` (the same images with labels flipped at the stream's contamination rate, 25%), `selftrain`
(Amendment 18's label-free candidate). Four policies: no_update, never_gate, always_gate, tiered.

  python -m shiftguard.tiered run --backbone dinov2_vits14 --seeds 2100 ... # one job
  python -m shiftguard.tiered design --backbone dinov2_vits14              # practice seeds
  python -m shiftguard.tiered                                              # analyse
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
from .simulate import build_world, frozen_params
from .stats import holm

SOURCES = ("clean", "noisy", "selftrain")
POLICIES = ("no_update", "never_gate", "always_gate", "tiered")
# Declared in docs/AMENDMENT_19.md: (metric, a, b, predicted sign of a - b), per-seed means over all units
DECLARED = (
    ("cost", "tiered", "always_gate", -1),
    ("harmful", "tiered", "never_gate", -1),
    ("cost", "tiered", "never_gate", -1),
)


def _draw(rng, pool, n):
    return np.sort(rng.choice(pool, min(n, len(pool)), replace=False))


def units(
    p: dict,
    world,
    backbone: str,
    seed: int,
    shift: str,
    cfg: dict,
    taus,
    rejects=(),
    gain_gate=False,
    difficulty=False,
    certified=None,
) -> list[dict]:
    """One unit per candidate source. `rejects` (Amendment 20) adds three-tier policies: a verified
    candidate whose noise estimate is at least the reject threshold is refused without gate labels.
    On an external world with a real shift (Amendment 20), `shift` is "shifted": the candidate is
    trained and tested on the photographs taken under the changed condition."""
    idx, F, y = world.idx, world.F, world.y
    champ = world.champion
    tr, cal, te, pool = idx["train"], idx["val_cal"], idx["test"], idx["stream"]
    variants = list(p["shifts"]["variants"])
    if world.external:
        pool, te = world.pools["shifted"], world.oracle_rows["shifted"][1]
    rng = np.random.default_rng([1919, seed, variants.index(shift) if shift in variants else 99])
    lab = _draw(rng, pool, cfg["n_labels"])
    hold = _draw(rng, np.setdiff1d(pool, lab), cfg["m_gate"])
    flip = rng.random(len(lab)) < cfg["contamination"]
    Xs = F["clean"] if world.external else F[shift]
    Xte, yte = Xs[te], y[te]
    mcfg = p["model"]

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
            mcfg,
            seed,
            version,
            sample_weight=w,
            X_base=F["clean"][idx["val_gate"]],
            y_base=y[idx["val_gate"]],
        )

    def noise_fit(X, yy):
        w = np.r_[np.ones(len(tr)), np.full(len(yy) - len(tr), cfg["verified_weight"])]
        return fit_head(X, yy, mcfg["pca_components"], mcfg["C"], seed, sample_weight=w)

    def noise_at(rows, labels):
        v = C.feedback_noise(F["clean"][tr], y[tr], Xs[rows], labels, noise_fit, seed=seed)
        return float(v) if np.isfinite(v) else float("inf")

    def noise(labels):
        return noise_at(lab, labels)

    pr = champ.proba(Xs[pool])
    conf = (pr >= cfg["pseudo_hi"]) | (pr <= cfg["pseudo_lo"])
    y_noisy = np.where(flip, 1 - y[lab], y[lab])
    cands = {
        "clean": (build(Xs[lab], y[lab], cfg["verified_weight"], "clean"), noise(y[lab]), cfg["n_labels"], True),
        "noisy": (build(Xs[lab], y_noisy, cfg["verified_weight"], "noisy"), noise(y_noisy), cfg["n_labels"], True),
        "selftrain": (
            build(Xs[pool][conf], (pr[conf] >= cfg["pseudo_hi"]).astype(int), 1.0, "selftrain"),
            np.nan,
            0,
            False,
        ),
    }
    gcfg = p["controller"]["gate"]
    holdout = (Xs[hold], y[hold])
    noise_ref = noise_at(hold, y[hold]) if gain_gate else None
    if difficulty:  # Amendment 22: label-free signals of how hard correct labels are to fit under this shift
        pc = champ.proba(F["clean"][cal])
        v = C.feedback_noise(F["clean"][tr], y[tr], F["clean"][cal], y[cal], noise_fit, seed=seed)
        diff = {
            "uncert_shift": round(float(np.mean(np.minimum(pr, 1 - pr))), 5),
            "uncert_ref": round(float(np.mean(np.minimum(pc, 1 - pc))), 5),
            "noise_cal": round(float(v), 5) if np.isfinite(v) else None,
        }
    costs = p["costs"]

    def ba(m):
        return float(balanced_accuracy_score(yte, m.proba(Xte) >= m.threshold))

    def err(m):
        return float(np.mean((m.proba(Xte) >= m.threshold) != yte))

    base = ba(champ)
    out = []
    for src, (cand, nz, n_lab, verified) in cands.items():
        min_gain = gcfg["min_gain"] if verified else cfg["labelfree_min_gain"]
        g = C.gate(champ, cand, world.golden, holdout, nz if verified else 0.0, {**gcfg, "min_gain": min_gain})
        gated = cand if g["passed"] else champ
        if gain_gate:  # Amendment 21: the same gate without its label-noise check (golden set and holdout gain only)
            g2 = C.gate(champ, cand, world.golden, holdout, 0.0, {**gcfg, "min_gain": min_gain})
            gated2 = cand if g2["passed"] else champ
            # ... and with the noise check measured against the same estimator on the gate's own verified holdout
            # labels (how hard correct labels are to fit under this shift): excess = noise - noise_ref
            excess = (nz - noise_ref) if verified else 0.0
            g3 = C.gate(champ, cand, world.golden, holdout, excess, {**gcfg, "min_gain": min_gain})
            gated3 = cand if g3["passed"] else champ

        def outcome(m, labels):
            b = ba(m)
            harmful = bool(m is not champ and b < base - cfg["harm_margin"])
            cost = cfg["horizon_items"] * err(m) * costs["decision_error"] + labels * costs["verified_label"]
            return {
                "ba_shifted": round(b, 4),
                "updated": m is not champ,
                "harmful": harmful,
                "labels": labels,
                "cost": round(cost + harmful * costs["harmful_update"], 2),
            }

        row = {
            "seed": seed,
            "backbone": backbone,
            "shift": shift,
            "source": src,
            "noise": None if not verified else round(nz, 4),
            "gate_passed": g["passed"],
            "policies": {},
        }
        row["policies"]["no_update"] = outcome(champ, 0)
        row["policies"]["never_gate"] = outcome(cand, n_lab)
        row["policies"]["always_gate"] = outcome(gated, n_lab + len(hold))
        for tau in taus:
            direct = verified and nz <= tau
            key = "tiered" if len(taus) == 1 else f"tiered_{tau}"
            row["policies"][key] = outcome(cand, n_lab) if direct else outcome(gated, n_lab + len(hold))
            row["policies"][key]["direct"] = bool(direct)
        if gain_gate:
            row["policies"]["gain_gate"] = outcome(gated2, n_lab + len(hold))
            row["policies"]["calibrated_gate"] = outcome(gated3, n_lab + len(hold))
            row["noise_ref"] = round(noise_ref, 4)
        if certified is not None:  # Amendment 23: lower confidence bound on the holdout BA gain, level alpha
            from .certify import certify

            gc = C.gate(champ, cand, world.golden, holdout, 0.0, {**gcfg, "min_gain": -1.0})
            sf = cfg.get("signflip", False)
            ct = certify(champ, cand, holdout, gc["checks"]["golden_ok"], certified, seed, signflip=sf)
            row["certify"] = ct
            for m in ("exact", "bootstrap", "signflip") if sf else ("exact", "bootstrap"):
                row["policies"][f"certified_{m}"] = outcome(cand if ct[m] else champ, n_lab + len(hold))
        if difficulty:
            row.update(diff)
        for th in rejects:
            direct = verified and nz <= taus[0]
            refused = verified and nz >= th
            key = "three_tier" if len(rejects) == 1 else f"three_tier_{th}"
            if refused:
                row["policies"][key] = outcome(champ, n_lab)
            elif direct:
                row["policies"][key] = outcome(cand, n_lab)
            else:
                row["policies"][key] = outcome(gated, n_lab + len(hold))
            row["policies"][key]["refused"] = bool(refused)
        out.append(row)
    return out


def run(backbone: str, seeds: list[int], sub: str, taus) -> list[dict]:
    p = frozen_params(load_params())
    cfg = p["amendment19"]
    rows = []
    for seed in seeds:
        world = build_world(p, backbone, seed)
        for shift in cfg["shifts"]:
            rows += units(p, world, backbone, seed, shift, cfg, taus)
    d = path("results", "amendment19", sub, "x").parent
    (d / f"{backbone}_{seeds[0]}_{seeds[-1]}.json").write_text(json.dumps(rows, indent=1))
    return rows


def flatten(rows) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {**{k: r[k] for k in ("seed", "backbone", "shift", "source")}, "policy": k, **v}
            for r in rows
            for k, v in r["policies"].items()
        ]
    )


def summarise(df: pd.DataFrame) -> dict:
    return {
        k: {
            "ba_shifted": round(float(v.ba_shifted.mean()), 4),
            "harmful_share": round(float(v.harmful.mean()), 4),
            "harmful_n": int(v.harmful.sum()),
            "labels": round(float(v.labels.mean()), 1),
            "cost": round(float(v.cost.mean()), 2),
        }
        for k, v in df.groupby("policy")
    }


def main() -> None:
    from scipy import stats

    a = load_params()["amendment19"]
    rows = []
    for f in sorted(path("results", "amendment19", "runs").glob("*.json")):
        rows += json.loads(f.read_text())
    res: dict = {"declared_in": "docs/AMENDMENT_19.md", "seeds": a["seeds"], "tau": a["tau"], "n_units": 0}
    rows = [r for r in rows if r["seed"] in a["seeds"]]
    if rows:
        df = flatten(rows)
        res["n_units"] = len(rows)
        res["by_policy"] = summarise(df)
        res["by_source"] = {s: summarise(g) for s, g in df.groupby("source")}
        t = df[df.policy == "tiered"]
        res["tiered_direct_share_by_source"] = {s: round(float(g.direct.mean()), 4) for s, g in t.groupby("source")}
        per_seed = df.groupby(["seed", "policy"])[["harmful", "cost"]].mean().unstack("policy")
        fam = []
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
            r["as_predicted"] = bool(pa < 0.05 and np.sign(r["mean_diff_per_seed"]) == r["predicted_sign"])
        res["family_S"] = fam
        res["supported"] = all(r["as_predicted"] for r in fam)
        d = (per_seed["harmful"]["tiered"] - per_seed["harmful"]["always_gate"]).to_numpy()
        res["harmful_tiered_minus_always_gate_per_seed"] = round(float(d.mean()), 4)
    path("results", "amendment19", "analysis.json").write_text(json.dumps(res, indent=2))
    if rows:
        path("docs", "RESULTS_AMENDMENT_19.md").write_text(report(res))
    print(json.dumps({k: res.get(k) for k in ("n_units", "by_policy", "family_S", "supported")}, indent=1))


def report(res: dict) -> str:
    names = {
        "no_update": "No update",
        "never_gate": "Never gate",
        "always_gate": "Always gate (120 verified)",
        "tiered": f"Risk-tiered gate (tau = {res['tau']})",
    }
    L = [
        "# Amendment 19 results (generated by `python -m shiftguard.tiered`)",
        "",
        f"Declared in docs/AMENDMENT_19.md before any run on seeds {res['seeds'][0]}-{res['seeds'][-1]}; {res['n_units']} units",
        "(seed x backbone x shift x candidate source: clean labels, 25% flipped labels, label-free).",
        "",
        "| Policy | BA shifted | Harmful updates | Labels | Cost |",
        "|---|---|---|---|---|",
    ]
    for k in POLICIES:
        v = res["by_policy"][k]
        L.append(
            f"| {names[k]} | {v['ba_shifted']:.3f} | {v['harmful_n']} ({v['harmful_share']:.1%}) | {v['labels']:.0f} | {v['cost']:.1f} |"
        )
    L += [
        "",
        "## By candidate source (cost; harmful share)",
        "",
        "| Source | " + " | ".join(names[k] for k in POLICIES) + " |",
        "|---" * (len(POLICIES) + 1) + "|",
    ]
    for s in SOURCES:
        v = res["by_source"][s]
        L.append(f"| {s} | " + " | ".join(f"{v[k]['cost']:.1f}; {v[k]['harmful_share']:.1%}" for k in POLICIES) + " |")
    L += [
        "",
        f"Share of tiered candidates deployed without the gate, by source: {res['tiered_direct_share_by_source']}.",
        "",
        "## Family S (per-seed means over all units, Wilcoxon, two-sided, Holm)",
        "",
        "| Metric | Comparison | Predicted | Mean difference per seed | Seeds first lower | Holm p | As predicted |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in res["family_S"]:
        L.append(
            f"| {r['metric']} | {r['a']} - {r['b']} | {'higher' if r['predicted_sign'] > 0 else 'lower'} | {r['mean_diff_per_seed']:+.4f} | "
            f"{r['seeds_a_lower']}/{r['n_seeds']} | {r['p_holm']:.3f} | {'yes' if r['as_predicted'] else 'no'} |"
        )
    L += [
        "",
        f"**Declared hypothesis {'supported' if res['supported'] else 'NOT supported'}** (all three as predicted, Holm p < 0.05).",
        f"Harmful updates, tiered minus always-gate, per-seed mean (reported, not tested): {res['harmful_tiered_minus_always_gate_per_seed']:+.4f}.",
    ]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="analyse")
    ap.add_argument("--backbone")
    ap.add_argument("--seeds", type=int, nargs="+")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.backbone, a.seeds, "runs", [load_params()["amendment19"]["tau"]])
    elif a.cmd == "design":
        cfg = load_params()["amendment19"]
        run(a.backbone, a.seeds or cfg["design_seeds"], "design", cfg["tau_grid"])
    else:
        main()
