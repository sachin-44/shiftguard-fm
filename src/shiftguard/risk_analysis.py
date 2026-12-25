"""Deployment-level risk of the promotion gates (exploratory, not pre-registered; asked for by an outside
review). Uses only the committed per-unit files of Amendment 25 (candidate level) and Amendment 24 (whole
deployments inside the streaming controller).

The review's point: the 3.8% bound of Amendment 25 treats 760 non-improving candidates as independent,
but they share images, shifts, backbones and seeds; and the rate it bounds, P(promote | no true gain), is
not the risk an operator carries. This module reports, per gate:

- the false-promotion rate with one-sided 95% upper bounds that resample whole groups (seeds; parts, that
  is dataset and shift; and both at once), next to the pooled Clopper-Pearson bound;
- harm given promotion, P(true gain < -0.01 | promoted);
- power, P(promoted | true gain > 0) and P(promoted | true gain > 0.02), and the useful candidates refused;
- the chance of at least one harmful promotion over D independent decisions, from the per-decision rate
  and its group-resampled upper bound;
- reject-all and deploy-all as reference points;
- from Amendment 24's full deployments, the share of deployments with at least one harmful update.

  python -m shiftguard.risk_analysis
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

from .config import path

GATES = {
    "never_gate": "Deploy every candidate",
    "always_gate": "ShiftGuard gate (tuned)",
    "three_tier": "Three-tier gate (A20)",
    "calibrated_gate": "Calibrated gate (A21)",
    "certified_bootstrap": "Bootstrap lower-bound gate (A23)",
    "certified_signflip": "Sign-flip lower-bound gate (A25)",
}
B = 4000


def _a25() -> pd.DataFrame:
    rows = []
    for f in sorted(path("results", "amendment25", "runs", "x").parent.glob("*.json")):
        rows += json.loads(f.read_text())
    out = []
    for r in rows:
        gain = r["policies"]["never_gate"]["ba_shifted"] - r["policies"]["no_update"]["ba_shifted"]
        for k in GATES:
            out.append(
                {
                    "seed": r["seed"],
                    "part": r["part"],
                    "backbone": r["backbone"],
                    "source": r["source"],
                    "gate": k,
                    "gain": gain,
                    "promoted": bool(r["policies"][k]["updated"]),
                }
            )
    return pd.DataFrame(out)


def _boot_upper(df: pd.DataFrame, stat, by: tuple[str, ...], rng, q: float = 0.95) -> float:
    """One-sided upper bound of stat(df) resampling whole groups; with two keys, both are resampled
    independently (a pigeonhole bootstrap), which is conservative for crossed groupings."""
    keys = [np.array(sorted(df[k].unique())) for k in by]
    idx = {k: df.groupby(k).indices for k in by}
    vals = []
    for _ in range(B):
        picks = [rng.choice(v, len(v), replace=True) for v in keys]
        if len(by) == 1:
            ii = np.concatenate([idx[by[0]][g] for g in picks[0]])
        else:
            w0 = pd.Series(picks[0]).value_counts()
            w1 = pd.Series(picks[1]).value_counts()
            m = df[by[0]].map(w0).fillna(0).to_numpy() * df[by[1]].map(w1).fillna(0).to_numpy()
            ii = np.repeat(np.arange(len(df)), m.astype(int))
        s = stat(df.iloc[ii]) if len(ii) else np.nan
        vals.append(s)
    vals = np.array(vals, float)
    return float(np.nanquantile(vals, q))


def candidate_level() -> dict:
    df = _a25()
    rng = np.random.default_rng(2525)
    res = {}
    for k, name in GATES.items():
        g = df[df.gate == k]
        null = g[g.gain <= 0]
        n, x = len(null), int(null.promoted.sum())
        fp = lambda d: float(d[d.gain <= 0].promoted.mean())  # noqa: E731
        harm = lambda d: float((d.promoted & (d.gain < -0.01)).sum() / max(d.promoted.sum(), 1))  # noqa: E731
        per_decision = lambda d: float((d.promoted & (d.gain < -0.01)).mean())  # noqa: E731
        useful, big = g[g.gain > 0], g[g.gain > 0.02]
        r_dec = per_decision(g)
        r_up = max(_boot_upper(g, per_decision, by, rng) for by in (("seed",), ("part",)))
        row = {
            "name": name,
            "candidates": int(len(g)),
            "not_improving": n,
            "false_promotions": x,
            "false_promotion_rate": round(x / n, 4),
            "upper95_pooled_binomial": round(float(beta.ppf(0.95, x + 1, n - x)) if x < n else 1.0, 4),
            "upper95_by_seed": round(_boot_upper(g, fp, ("seed",), rng), 4),
            "upper95_by_part": round(_boot_upper(g, fp, ("part",), rng), 4),
            "upper95_by_seed_and_part": round(_boot_upper(g, fp, ("seed", "part"), rng), 4),
            "promoted": int(g.promoted.sum()),
            "harm_given_promotion": round(harm(g), 4),
            "harm_given_promotion_upper95_by_part": round(_boot_upper(g, harm, ("part",), rng), 4),
            "power_any_gain": round(float(useful.promoted.mean()), 4),
            "power_gain_over_0.02": round(float(big.promoted.mean()), 4) if len(big) else None,
            "useful_refused": int((~useful.promoted).sum()),
            "useful_candidates": int(len(useful)),
            "harmful_promotion_per_decision": round(r_dec, 4),
            "harmful_promotion_per_decision_upper95": round(r_up, 4),
            "p_at_least_one_harmful": {
                str(D): {
                    "point": round(1 - (1 - r_dec) ** D, 4),
                    "upper95": round(1 - (1 - r_up) ** D, 4),
                }
                for D in (10, 20, 100)
            },
        }
        res[k] = row
    res["reject_all"] = {
        "name": "Reject every candidate",
        "false_promotion_rate": 0.0,
        "power_any_gain": 0.0,
        "useful_refused": int((df[(df.gate == "never_gate")].gain > 0).sum()),
    }
    res["groups"] = {
        "seeds": int(df.seed.nunique()),
        "parts": sorted(df.part.unique().tolist()),
        "backbones": sorted(df.backbone.unique().tolist()),
        "sources": sorted(df.source.unique().tolist()),
    }
    return res


def deployment_level() -> dict:
    fs = sorted(path("results", "amendment24", "runs", "x").parent.glob("*.csv"))
    df = pd.concat([pd.read_csv(f).assign(part=Path(f).stem.rsplit("_", 1)[0]) for f in fs], ignore_index=True)
    rng = np.random.default_rng(2424)
    out = {"deployments_per_policy": int(len(df) / df.policy.nunique())}
    for k, g in df.groupby("policy"):
        any_h = lambda d: float((d.harmful_updates > 0).mean())  # noqa: E731
        out[k] = {
            "share_with_any_harmful_update": round(any_h(g), 4),
            "upper95_by_seed": round(_boot_upper(g, any_h, ("seed",), rng), 4),
            "upper95_by_part": round(_boot_upper(g, any_h, ("part",), rng), 4),
            "promotions_per_deployment": round(float(g.promotions.mean()), 3),
            "blocked_per_deployment": round(float(g.blocked.mean()), 3),
            "harmful_per_promotion": round(float(g.harmful_updates.sum() / max(g.promotions.sum(), 1)), 4),
        }
    return out


def report(res: dict) -> str:
    c, d = res["candidate_level"], res["deployment_level"]
    L = [
        "# Deployment-level risk of the promotion gates (exploratory, not pre-registered)",
        "",
        "Generated by `python -m shiftguard.risk_analysis` from the committed per-unit files of Amendments 25 and 24.",
        f"Amendment 25 has {c['groups']['seeds']} seeds, {len(c['groups']['parts'])} parts (dataset and shift), "
        f"{len(c['groups']['backbones'])} backbones and {len(c['groups']['sources'])} label sources; candidates "
        "that share a seed or a part are not independent, so the bounds below resample whole groups.",
        "",
        "## Candidate level (Amendment 25)",
        "",
        "| Gate | False promotions | Rate | 95% upper: pooled | by seed | by part | by seed and part | "
        "Harm given promotion | Promoted when it helps | Useful refused |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for k in GATES:
        r = c[k]
        L.append(
            f"| {r['name']} | {r['false_promotions']}/{r['not_improving']} | {r['false_promotion_rate']:.1%} | "
            f"{r['upper95_pooled_binomial']:.1%} | {r['upper95_by_seed']:.1%} | {r['upper95_by_part']:.1%} | "
            f"{r['upper95_by_seed_and_part']:.1%} | {r['harm_given_promotion']:.1%} (upper {r['harm_given_promotion_upper95_by_part']:.1%}) | "
            f"{r['power_any_gain']:.1%} | {r['useful_refused']}/{r['useful_candidates']} |"
        )
    ra = c["reject_all"]
    L += [
        f"| {ra['name']} | 0 | 0.0% | | | | | | 0.0% | {ra['useful_refused']} |",
        "",
        "## Chance of at least one harmful promotion over a deployment",
        "",
        "From the per-decision rate of harmful promotions (true gain below -0.01) and its group-resampled 95% upper "
        "bound, assuming decisions independent of each other (they are not, so this is a guide, not a bound).",
        "",
        "| Gate | Per decision | 10 decisions | 20 decisions | 100 decisions |",
        "|---|---|---|---|---|",
    ]
    for k in GATES:
        r = c[k]
        p = r["p_at_least_one_harmful"]
        L.append(
            f"| {r['name']} | {r['harmful_promotion_per_decision']:.2%} (upper {r['harmful_promotion_per_decision_upper95']:.2%}) | "
            + " | ".join(f"{p[D]['point']:.0%} (upper {p[D]['upper95']:.0%})" for D in ("10", "20", "100"))
            + " |"
        )
    L += [
        "",
        f"## Whole deployments inside the streaming controller (Amendment 24, {d['deployments_per_policy']} deployments per policy)",
        "",
        "| Policy | Deployments with at least one harmful update | 95% upper by seed | by part | Promotions | Blocked | Harmful per promotion |",
        "|---|---|---|---|---|---|---|",
    ]
    for k, r in d.items():
        if not isinstance(r, dict):
            continue
        L.append(
            f"| {k} | {r['share_with_any_harmful_update']:.1%} | {r['upper95_by_seed']:.1%} | {r['upper95_by_part']:.1%} | "
            f"{r['promotions_per_deployment']} | {r['blocked_per_deployment']} | {r['harmful_per_promotion']:.1%} |"
        )
    return "\n".join(L) + "\n"


def main() -> dict:
    res = {
        "note": "exploratory, not pre-registered",
        "candidate_level": candidate_level(),
        "deployment_level": deployment_level(),
    }
    d = path("results", "risk", "x").parent
    d.mkdir(parents=True, exist_ok=True)
    (d / "analysis.json").write_text(json.dumps(res, indent=2))
    path("docs", "RESULTS_RISK.md").write_text(report(res))
    return res


if __name__ == "__main__":
    main()
    print(path("docs", "RESULTS_RISK.md").read_text())
