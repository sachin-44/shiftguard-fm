"""Stage `report`: turn the result files into the Markdown tables used by the README and report.

Every number in docs/RESULTS.md is read from a file the pipeline wrote; nothing is typed by hand.

Two runs are reported side by side and neither replaces the other:
  - Amendment 1 (docs/AMENDMENT_1.md): seeds 400-409, the declared operational cost, the new
    baselines, sg_budget, leave-one-category-out and MVTec AD 2. Read from
    results/amendment1/analysis.json, results/stream/, results/loco/ and results/external/.
  - v1 (docs/PREREGISTRATION.md): seeds 300-309, kept exactly as first reported. Read from the
    archive in results/v1/ with the v1 cost (no price on labels or reviews).
"""

from __future__ import annotations

import json

import pandas as pd

from .config import load_params, path
from .stats import holm, paired

POLICY_ORDER = [
    "static",
    "drift_only",
    "shiftguard",
    "sg_no_gate",
    "sg_no_rollback",
    "sg_no_investigate",
    "sg_no_abstain",
    "sg_naive_trigger",
    "sg_no_label_check",
]
SCENARIO_ORDER = ["stable", "lighting", "prevalence", "blur", "contaminated", "failed_update"]
NEW_FAMILIES = ["camera_shift", "jpeg", "lens_dirt"]
SUITE = SCENARIO_ORDER + ["heavy_blur"] + NEW_FAMILIES  # the pre-registered confirmatory suite
PRIMARY = ("harmful_updates", "shiftguard", "drift_only")
SECONDARY = [
    ("decision_errors", "shiftguard", "static"),
    ("decision_errors", "shiftguard", "drift_only"),
    ("unnecessary_retrains", "shiftguard", "drift_only"),
    ("cost", "shiftguard", "static"),
    ("cost", "shiftguard", "drift_only"),
]
NAMES = {
    "harmful_updates": "Harmful updates",
    "decision_errors": "Decision errors",
    "unnecessary_retrains": "Unneeded retrains",
    "cost": "Total cost",
    "verified_labels": "Verified labels used",
}


# the v1 cost, as declared in docs/PREREGISTRATION.md (no price on labels or reviews)
V1_COST = {"decision_error": 1, "harmful_update": 25, "unnecessary_retrain": 10}
V1 = ("results", "v1")


def per_seed_totals(runs: pd.DataFrame, scenarios: list[str], p: dict | None = None) -> pd.DataFrame:
    """One row per (seed, policy): each metric summed over the given scenarios (v1 cost)."""
    w = V1_COST
    r = runs[runs.scenario.isin(scenarios)].copy()
    r["cost"] = (
        r.decision_errors * w["decision_error"]
        + r.harmful_updates * w["harmful_update"]
        + r.unnecessary_retrains * w["unnecessary_retrain"]
    )
    cols = [
        c for c in ["decision_errors", "harmful_updates", "unnecessary_retrains", "cost", "verified_labels"] if c in r
    ]
    return r.groupby(["seed", "policy"])[cols].sum().reset_index()


def compare(tot: pd.DataFrame, metric: str, a: str, b: str) -> dict:
    x = tot.pivot_table(index="seed", columns="policy", values=metric)
    return {"metric": metric, "a": a, "b": b, **paired((x[a] - x[b]).dropna().to_numpy())}


def _verdict(p_adj: float, mean: float, lower_is_better: bool = True) -> str:
    if p_adj >= 0.05:
        return "inconclusive"
    better = mean < 0 if lower_is_better else mean > 0
    return "ShiftGuard better" if better else "ShiftGuard worse"


def _cmp_row(c: dict, p_adj=None, label=None) -> str:
    pa = "" if p_adj is None else f" {p_adj:.3f} |"
    v = "" if p_adj is None else f" {_verdict(p_adj, c['mean_diff'])} |"
    lab = label or f"{NAMES.get(c['metric'], c['metric'])}: {c['a']} minus {c['b']}"
    return (
        f"| {lab} | {c['mean_diff']:+.2f} | [{c['ci95_low']:+.2f}, {c['ci95_high']:+.2f}] | "
        f"{c['seeds_first_lower']} lower, {c['seeds_tied']} tied of {c['n_seeds']} | {c['p_value']:.3f} |{pa}{v}"
    )


def confirmatory_section(runs: pd.DataFrame, p: dict) -> list[str]:
    seeds = sorted(runs.seed.unique())
    suite = [s for s in SUITE if s in set(runs.scenario)]
    tot = per_seed_totals(runs, suite, p)
    prim = compare(tot, *PRIMARY)
    sec = [compare(tot, *c) for c in SECONDARY]
    adj = holm([c["p_value"] for c in sec])
    out = [
        "## v1 confirmatory result (seeds 300-309, kept as first reported)",
        "",
        f"Protocol fixed in docs/PREREGISTRATION.md before the run: {len(seeds)} new seeds "
        f"({', '.join(str(s) for s in seeds)}), the {len(suite)}-scenario suite ({', '.join(suite)}), each metric "
        "summed over the suite per seed, compared per seed (both policies see the same images). Test: exact "
        "two-sided sign-flip permutation test over seeds; interval: 95% percentile bootstrap of the mean "
        "paired difference. Negative differences favour ShiftGuard.",
        "",
        "**Primary comparison** (alpha 0.05, no correction needed: one test):",
        "",
        "| Comparison | Mean difference | 95% interval | Seeds | p | Verdict |",
        "|---|---|---|---|---|---|",
        _cmp_row(prim) + f" {_verdict(prim['p_value'], prim['mean_diff'])} |",
        "",
        "**Key secondary comparisons** (Holm-corrected as one family of five; a corrected p of 0.05 or more "
        "is reported as inconclusive whatever the mean):",
        "",
        "| Comparison | Mean difference | 95% interval | Seeds | p | Holm p | Verdict |",
        "|---|---|---|---|---|---|---|",
    ]
    out += [_cmp_row(c, a) for c, a in zip(sec, adj, strict=True)]
    w = V1_COST
    out += [
        "",
        f"Total cost = decision errors + {w['harmful_update']} x harmful updates + "
        f"{w['unnecessary_retrain']} x unneeded retrains (the v1 cost; it put no price on labels or reviews, "
        "which Amendment 1 corrects).",
        "",
        "Per-seed totals over the suite (mean ± 95% t-interval half-width over seeds). Verified labels "
        "counts every stream item whose ground-truth label the policy received, including the extra "
        "labels ShiftGuard's INVESTIGATE action requests, so the labelling budget is visible as a cost:",
        "",
        "| Policy | Decision errors | Harmful updates | Unneeded retrains | Total cost | Verified labels |",
        "|---|---|---|---|---|---|",
    ]
    from scipy import stats as sps

    for pol in [q for q in POLICY_ORDER if q in set(tot.policy)]:
        g = tot[tot.policy == pol]
        cells = []
        for c, d in (
            ("decision_errors", 1),
            ("harmful_updates", 2),
            ("unnecessary_retrains", 2),
            ("cost", 1),
            ("verified_labels", 0),
        ):
            if c not in g:
                cells.append("n/a")
                continue
            v = g[c].to_numpy(dtype=float)
            h = sps.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / len(v) ** 0.5 if len(v) > 1 else float("nan")
            cells.append(_pm(v.mean(), h, d))
        name = f"**{pol}**" if pol == "shiftguard" else pol
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    out.append("")
    return out


def exploratory_section(runs: pd.DataFrame, p: dict) -> list[str]:
    out = [
        "## v1 exploratory comparisons (no claims)",
        "",
        "Same paired test and interval, uncorrected p-values. These were not declared as hypotheses; read "
        "them as descriptions, not findings.",
        "",
        "| Comparison | Mean difference | 95% interval | Seeds | p |",
        "|---|---|---|---|---|",
    ]
    groups = [
        ("six main scenarios", SCENARIO_ORDER),
        ("heavy_blur", ["heavy_blur"]),
        ("three new shift families", NEW_FAMILIES),
    ] + [(s, [s]) for s in NEW_FAMILIES]
    for gname, scen in groups:
        if not set(scen) <= set(runs.scenario):
            continue
        tot = per_seed_totals(runs, scen, p)
        for metric, a, b in (
            ("decision_errors", "shiftguard", "static"),
            ("decision_errors", "shiftguard", "drift_only"),
            ("harmful_updates", "shiftguard", "drift_only"),
        ):
            c = compare(tot, metric, a, b)
            out.append(_cmp_row(c, label=f"{gname}, {NAMES[metric].lower()}: {a} minus {b}"))
    suite = [s for s in SUITE if s in set(runs.scenario)]
    tot = per_seed_totals(runs, suite, p)
    for abl in [q for q in POLICY_ORDER if q.startswith("sg_") and q in set(tot.policy)]:
        for metric in ("decision_errors", "harmful_updates"):
            c = compare(tot, metric, abl, "shiftguard")
            out.append(_cmp_row(c, label=f"whole suite, {NAMES[metric].lower()}: {abl} minus shiftguard"))
    out.append("")
    return out


def _pm(mean, ci, digits=3):
    if pd.isna(mean):
        return "n/a"
    if pd.isna(ci):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {ci:.{digits}f}"


def offline_table(df: pd.DataFrame) -> str:
    rows = [
        "| Experiment | Backbone | Condition | AUROC | Balanced acc. | Recall | False reject | ECE |",
        "|---" * 8 + "|",
    ]
    for _, r in df.iterrows():
        rows.append(
            f"| {r.experiment} | {r.backbone} | {r.variant} | {_pm(r.auroc, r.auroc_ci95)} | "
            f"{_pm(r.balanced_acc, r.balanced_acc_ci95)} | {_pm(r.recall, r.recall_ci95)} | "
            f"{_pm(r.false_reject_rate, r.false_reject_rate_ci95)} | {_pm(r.ece, r.ece_ci95)} |"
        )
    return "\n".join(rows)


def stream_table(df: pd.DataFrame, scenario: str, policies: list[str]) -> str:
    cols = [
        ("decision_errors", "Decision errors", 1),
        ("post_change_oracle_ba", "Bal. acc. after change", 3),
        ("system_recall", "Recall", 3),
        ("false_reject_rate", "False reject", 3),
        ("review_coverage", "Sent to review", 3),
        ("unnecessary_retrains", "Unneeded retrains", 2),
        ("harmful_updates", "Harmful updates", 2),
        ("blocked", "Blocked", 2),
        ("rollbacks", "Rollbacks", 2),
        ("label_alerts", "Label alerts", 2),
    ]
    if scenario == "failed_update":
        cols.append(("recovery_batches", "Batches on faulty model", 1))
    head = "| Policy | " + " | ".join(c[1] for c in cols) + " |"
    rows = [head, "|---" * (len(cols) + 1) + "|"]
    sub = df[df.scenario == scenario].set_index("policy")
    for pol in policies:
        if pol not in sub.index:
            continue
        r = sub.loc[pol]
        cells = [_pm(r[c], r.get(f"{c}_ci95"), d) if c in r.index else "n/a" for c, _, d in cols]
        name = f"**{pol}**" if pol == "shiftguard" else pol
        rows.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def _paired(runs: pd.DataFrame, scenario: str, a: str, b: str, col: str) -> tuple[float, float, int, int]:
    """Mean and 95% t half-width of (a - b) per seed, and in how many seeds a < b."""
    from scipy import stats

    x = runs[(runs.scenario == scenario)].pivot_table(index="seed", columns="policy", values=col)
    d = (x[a] - x[b]).dropna().to_numpy(dtype=float)
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5 if len(d) > 1 else 0.0
    return float(d.mean()), float(h), int((d < 0).sum()), len(d)


def heavy_blur_section(st: pd.DataFrame, p: dict) -> list[str]:
    runs = pd.read_csv(path(*V1, "stream", "stream_runs.csv"))
    sigma = p["shifts"]["heavy_blur"]["sigma"]
    out = [
        "### heavy_blur (held out from tuning and design)",
        "",
        f"Defocus sigma {sigma} from batch {p['stream']['change_at']}, fixed before any run and never used "
        "for tuning or design. It is meant to be the case where retraining helps.",
        "",
        stream_table(st, "heavy_blur", POLICY_ORDER),
        "",
        "Paired difference per seed (same stream for both policies), decision errors:",
        "",
        "| Comparison | Mean difference | Seeds where the first is better |",
        "|---|---|---|",
    ]
    for a, b in (("shiftguard", "static"), ("drift_only", "static"), ("shiftguard", "drift_only")):
        m, h, k, n = _paired(runs, "heavy_blur", a, b, "decision_errors")
        out.append(f"| {a} minus {b} | {m:+.1f} ± {h:.1f} | {k} of {n} |")
    out.append("")
    return out


def check_section(ck: pd.DataFrame, p: dict, seeds: list[int], amended: bool = False) -> list[str]:
    c = p["check"]
    which = "Amendment 1" if amended else "v1"
    out = [
        f"## {which} label-quality rule at two contamination rates (exploratory)",
        "",
        f"Seeds {', '.join(str(s) for s in seeds)} and contamination "
        f"{' and '.join(f'{k:.0%}' for k in sorted(ck.contamination.unique()))}; scenario "
        f"`{c['scenario']}`; {which} thresholds frozen from tuning before this run. Neither the rule nor any threshold was changed "
        "after seeing these results.",
        "",
        "| Flipped labels | Policy | Decision errors | Harmful updates | Unneeded retrains | Blocked | Label alerts |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, r in ck.iterrows():
        name = f"**{r.policy}**" if r.policy == "shiftguard" else r.policy
        out.append(
            f"| {r.contamination:.0%} | {name} | {_pm(r.decision_errors, r.decision_errors_ci95, 1)} | "
            f"{_pm(r.harmful_updates, r.harmful_updates_ci95, 2)} | "
            f"{_pm(r.unnecessary_retrains, r.unnecessary_retrains_ci95, 2)} | "
            f"{_pm(r.blocked, r.blocked_ci95, 2)} | {_pm(r.label_alerts, r.label_alerts_ci95, 2)} |"
        )
    out.append("")
    return out


COLAB_NOTEBOOK = "notebooks/colab_reproduction_executed.ipynb"


def colab_section() -> list[str]:
    """Summarise the executed Colab notebook, if one is committed: every value is read from its outputs."""
    import re

    nb_path = path(*COLAB_NOTEBOOK.split("/"))
    if not nb_path.exists():
        return []
    nb = json.loads(nb_path.read_text())
    text = ""
    for cell in nb["cells"]:
        for o in cell.get("outputs", []):
            if "text" in o:
                text += "".join(o["text"])
            elif "data" in o and "text/plain" in o["data"]:
                text += "".join(o["data"]["text/plain"]) + "\n"
    text = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", text)
    lines = [ln.rstrip() for ln in text.splitlines()]
    commit = next((ln.split()[0][:7] for ln in lines if re.match(r"^[0-9a-f]{40} ", ln)), "?")
    device = next((ln.split(":", 1)[1].strip() for ln in lines if ln.startswith("device:")), "?")
    versions = next((ln for ln in lines if ln.startswith("torch ")), "")
    audit = next((ln for ln in lines if "audit passed=" in ln), "")
    shas = {ln.split(":")[0].strip() for ln in lines if "matches the pin" in ln}
    rows = []
    for ln in lines:
        m = re.match(r"^\s*(\w+)\s+(\d+)\s+([0-9.]+)\s+([0-9.]+)$", ln)
        if m:
            rows.append(m.groups())
    verdict = "REPRODUCED" if any(ln.strip() == "REPRODUCED" for ln in lines) else "not reproduced"
    cmp_rows = []
    for ln in lines:
        m = re.match(r"^\s*(\w+) (\w+) - (\w+): here (-?[0-9.]+), committed (-?[0-9.]+)$", ln)
        if m:
            cmp_rows.append(m.groups())
    out = [
        "## Independent reproduction on Colab",
        "",
        f"Read from the executed notebook `{COLAB_NOTEBOOK}` (repository commit {commit}, {device}; {versions}).",
        "",
        f"- Leakage audit on Colab: {audit.strip() or 'not found in the outputs'}",
        f"- Released features matching their SHA-256 pins: {len(shas)} of 2 ({', '.join(sorted(shas))})",
        f"- DINOv2 re-extracted on the GPU at the pinned commit and compared with the release: {verdict}",
        "",
    ]
    if rows:
        out += ["| Variant | Images | Min cosine | Max abs. difference |", "|---|---|---|---|"]
        out += [f"| {v} | {n} | {c} | {d} |" for v, n, c, d in rows]
        out.append("")
    if cmp_rows:
        same = sum(a == b for *_, a, b in cmp_rows)
        out += [
            f"`dvc repro` of the whole pipeline on Colab: {same} of {len(cmp_rows)} pre-registered differences "
            "equal the committed values.",
            "",
            "| Metric | Comparison | Colab | Committed |",
            "|---|---|---|---|",
        ]
        out += [f"| {NAMES.get(m, m)} | {a} − {b} | {x} | {y} |" for m, a, b, x, y in cmp_rows]
        out.append("")
    return out


AM_NAMES = {**NAMES, "operational_cost": "Operational cost", "reviewed_items": "Reviewed items"}
AM_ORDER = [
    "static",
    "drift_only",
    "drift_only_m",
    "drift_gate",
    "drift_gate_m",
    "periodic",
    "periodic_m",
    "shadow",
    "shadow_m",
    "unc_review",
    "shiftguard",
    "sg_budget",
    "sg_no_gate",
    "sg_no_rollback",
    "sg_naive_trigger",
    "sg_no_investigate",
    "sg_no_abstain",
    "sg_no_label_check",
    "sg_no_artifact_check",
]
POLICY_NOTES = {
    "static": "never retrains",
    "drift_only": "retrains on every drift alarm, promotes without a gate",
    "drift_gate": "retrains on drift, promotes through the same gate as ShiftGuard",
    "periodic": "retrains every K batches (K tuned), gated",
    "shadow": "retrains on drift, runs the candidate in shadow, promotes if it wins on labelled shadow traffic",
    "unc_review": "never retrains; widens human review when uncertainty rises",
    "shiftguard": "the decision table R1-R6 with gate, rollback, label check and artifact check",
    "sg_budget": "ShiftGuard plus the label-budget (value-of-information) rule",
}


def _row(c: dict, unit_word: str = "seeds", verdict_key: str = "verdict") -> str:
    lab = f"{AM_NAMES.get(c['metric'], c['metric'])}: {c['a']} minus {c['b']}"
    holm_p = f" {c['p_holm']:.3f} |" if "p_holm" in c else ""
    v = (c.get(verdict_key) or "").replace("first better", f"{c['a']} better").replace("first worse", f"{c['a']} worse")
    return (
        f"| {lab} | {c['mean_diff']:+.2f} | [{c['ci95_low']:+.2f}, {c['ci95_high']:+.2f}] | "
        f"{c['seeds_first_lower']} lower, {c['seeds_tied']} tied of {c['n_seeds']} {unit_word} | "
        f"{c['p_value']:.3f} |{holm_p} {v} |"
    )


def _totals_table(means: dict, stds: dict | None, metrics: list[str], order: list[str]) -> list[str]:
    hdr = "| Policy | " + " | ".join(AM_NAMES.get(m, m) for m in metrics) + " |"
    out = [hdr, "|---" * (len(metrics) + 1) + "|"]
    pols = [q for q in order if q in means[metrics[0]]]
    for pol in pols:
        cells = []
        for m in metrics:
            v = means[m][pol]
            d = 0 if m in ("verified_labels", "reviewed_items") else 1
            cells.append(f"{v:.{d}f} ± {stds[m][pol]:.{d}f}" if stds else f"{v:.{d}f}")
        name = f"**{pol}**" if pol in ("shiftguard", "sg_budget") else pol
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    return out


def amendment_sections(an: dict, p: dict) -> list[str]:
    out = []
    c = p["costs"]
    cost_txt = (
        f"Operational cost = {c['decision_error']} x decision errors + {c['harmful_update']} x harmful updates + "
        f"{c['unnecessary_retrain']} x unneeded retrains + {c['verified_label']} x verified labels + "
        f"{c['reviewed_item']} x images sent to human review (declared in Amendment 1)."
    )
    conf = an.get("confirmatory")
    if conf:
        pr = conf["primary"]
        out += [
            "## Amendment 1 confirmatory result (VisA, seeds 400-409)",
            "",
            f"Declared in docs/AMENDMENT_1.md and pinned before these seeds were run. {len(conf['seeds'])} seeds "
            f"({', '.join(str(s) for s in conf['seeds'])}), the {len(conf['suite'])}-scenario suite, each metric "
            "summed over the suite per seed and compared per seed (all policies see the same images). Exact "
            "two-sided sign-flip test over seeds; 95% percentile bootstrap interval of the mean paired "
            "difference. Negative differences favour the first policy. Thresholds and K were frozen by tuning "
            "on separate seeds before this run.",
            "",
            cost_txt,
            "",
            "**Primary comparison** (one test, alpha 0.05):",
            "",
            "| Comparison | Mean difference | 95% interval | Units | p | Verdict |",
            "|---|---|---|---|---|---|",
            _row(pr),
            "",
            "**Key secondary comparisons** (Holm-corrected as one family of nine; a corrected p of 0.05 or "
            "more is reported as inconclusive whatever the mean):",
            "",
            "| Comparison | Mean difference | 95% interval | Units | p | Holm p | Verdict |",
            "|---|---|---|---|---|---|---|",
        ]
        out += [_row(r) for r in conf["secondary"]]
        out += [
            "",
            "Per-seed totals over the suite, mean ± standard deviation over seeds. `_m` marks a baseline "
            "whose label rate is matched to ShiftGuard's, so the comparison is not won by buying more labels.",
            "",
        ]
        out += _totals_table(
            conf["totals_mean"],
            conf["totals_std"],
            ["operational_cost", "decision_errors", "harmful_updates", "unnecessary_retrains", "verified_labels"]
            + ["reviewed_items"],
            AM_ORDER,
        )
        out += ["", "What each baseline does:", ""]
        out += [f"- `{k}`: {v}" for k, v in POLICY_NOTES.items()]
        out.append("")
    if an.get("pareto"):
        front = [r for r in an["pareto"] if not r["dominated_by"]]
        out += [
            "## Trade-off view (Pareto front, exploratory)",
            "",
            "No single cost weighting is assumed here. A policy is on the front when no other policy has at "
            "most its decision errors, harmful updates and verified labels, and strictly fewer of one. Means "
            "per seed over the suite.",
            "",
            "| Policy | Decision errors | Harmful updates | Verified labels | On the front | Dominated by |",
            "|---|---|---|---|---|---|",
        ]
        order = {q: i for i, q in enumerate(AM_ORDER)}
        for r in sorted(an["pareto"], key=lambda r: order.get(r["policy"], 99)):
            dom = ", ".join(r["dominated_by"][:4]) + (" ..." if len(r["dominated_by"]) > 4 else "")
            out.append(
                f"| {r['policy']} | {r['decision_errors']:.1f} | {r['harmful_updates']:.2f} | "
                f"{r['verified_labels']:.0f} | {'yes' if not r['dominated_by'] else 'no'} | {dom or '-'} |"
            )
        out += ["", f"On the front: {', '.join(r['policy'] for r in front)}.", ""]
    if an.get("sensitivity"):
        out += [
            "## Sensitivity to the price of a human check (exploratory)",
            "",
            "Operational cost recomputed with the price of a verified label and of a reviewed image both set "
            "to each value; other weights unchanged. Uncorrected p-values.",
            "",
            "| Price | Comparison | Mean difference | 95% interval | p |",
            "|---|---|---|---|---|",
        ]
        for r in an["sensitivity"]:
            out.append(
                f"| {r['price']} | {r['a']} minus {r['b']} | {r['mean_diff']:+.2f} | "
                f"[{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}] | {r['p_value']:.3f} |"
            )
        out.append("")
    lo = an.get("loco")
    if lo:
        out += [
            "## Leave-one-category-out (VisA, seeds 400-409)",
            "",
            "For each of the six categories the controller and K were re-tuned on the other five (tuning seeds "
            "only), then run on the held-out category alone. The unit is the category (n = 6), so the smallest "
            "possible exact p is 2/64 = 0.031; Holm family of three. **A design error in the amendment, found "
            "when reading these results:** Holm multiplies the smallest p by three, so the smallest corrected p "
            f"this design can produce is {lo.get('smallest_attainable_holm_p', 0.09375):.3f}. No LOCO comparison "
            "could ever be confirmed, even with all six categories agreeing; the amendment wrongly said six of "
            "six would be enough. The LOCO results are therefore descriptive. Distinct images per stream "
            "(single-category worlds reuse images): "
            + ", ".join(f"{k} {v:.0%}" for k, v in sorted(lo.get("distinct_image_share", {}).items()))
            + ".",
            "",
            "| Comparison | Mean difference | 95% interval | Units | p | Holm p | Verdict |",
            "|---|---|---|---|---|---|---|",
        ]
        out += [_row(r, "categories") for r in lo["family"]]
        pc = pd.DataFrame(lo["per_category"])
        piv = pc.pivot_table(index="held_out", columns="policy", values="operational_cost")
        hu = pc.pivot_table(index="held_out", columns="policy", values="harmful_updates")
        pols = [q for q in AM_ORDER if q in piv.columns]
        out += [
            "",
            "Operational cost per held-out category (mean of per-seed suite totals), and harmful updates in brackets:",
            "",
            "| Held-out category | " + " | ".join(pols) + " |",
            "|---" * (len(pols) + 1) + "|",
        ]
        for cat, r in piv.iterrows():
            out.append(f"| {cat} | " + " | ".join(f"{r[q]:.0f} ({hu.loc[cat, q]:.1f})" for q in pols) + " |")
        out += ["", "Thresholds chosen in each fold:", ""]
        for cat, v in sorted(lo["selected"].items()):
            ctl = ", ".join(f"{k} {val:g}" for k, val in v["controller"].items())
            out.append(f"- without {cat}: {ctl}; periodic K {v['periodic_every']}")
        out.append("")
    ex = an.get("external")
    if ex:
        out += [
            "## External test: MVTec AD 2, real lighting changes (seeds 500-509)",
            "",
            "A second dataset with real, photographed lighting changes (not synthetic). The DINOv2 features "
            "were extracted once and pinned by SHA-256; the controller thresholds are the frozen VisA ones, "
            "with no tuning on this data. The model on this data is weak (see the limitations), and the "
            f"shifted pool is small, so images repeat within a stream: on average "
            f"{ex['distinct_image_share']:.0%} of stream items are distinct images. Scenarios: "
            f"{', '.join(ex['scenarios'])}. Holm family of three.",
            "",
            "| Comparison | Mean difference | 95% interval | Units | p | Holm p | Verdict |",
            "|---|---|---|---|---|---|---|",
        ]
        out += [_row(r) for r in ex["family"]]
        out += ["", "Per-seed totals over the four scenarios (mean over seeds):", ""]
        out += _totals_table(
            ex["totals"],
            None,
            ["operational_cost", "decision_errors", "harmful_updates", "unnecessary_retrains", "verified_labels"],
            AM_ORDER,
        )
        ext_sum = path("results", "external", "external_summary.csv")
        if ext_sum.exists():
            es = pd.read_csv(ext_sum)
            pols = [q for q in ["static", "drift_only", "drift_gate", "shiftguard", "sg_budget"] if q in set(es.policy)]
            for sc in ex["scenarios"]:
                out += ["", f"### {sc}", "", stream_table(es, sc, pols)]
        out.append("")
    return out


def tuning_section(p: dict, d: tuple[str, ...], title: str, v1: bool) -> list[str]:
    sel_path = path(*d, "selected.json")
    if not sel_path.exists():
        return []
    sel = json.loads(sel_path.read_text())
    if not v1 and "tuning_scenarios" not in sel:
        return []  # still the v1 tuning output: Amendment 1 tuning has not been committed yet
    grid = pd.read_csv(path(*d, "grid.csv"))
    tc = p["tuning"]
    keys = list(sel["controller"])
    out = [f"## {title}", ""]
    if v1:
        out.append(
            f"{sel.get('n_configs', len(grid))} settings tried on the v1 tuning seeds with the v1 cost "
            "(errors + 25 x harmful + 10 x unneeded). Top five:"
        )
    else:
        out.append(
            f"Tuning seeds {', '.join(str(x) for x in sel['tuning_seeds'])} (other splits and streams than any "
            f"test seed), scenarios {', '.join(sel['tuning_scenarios'])} with the tuning stream (change at batch "
            f"{tc['stream']['change_at']}, contamination {tc['stream']['contamination']}). The declared "
            f"operational cost is minimised over {sel['n_configs']} settings. Edges extended once: "
            f"{sel['extended_once'] or 'none needed'}. Optimum strictly inside the final grid: "
            + ", ".join(f"{k} {'yes' if v else 'no'}" for k, v in sel["optimum_interior"].items())
            + f". Periodic K chosen from {sorted(int(k) for k in sel['periodic_costs'])}: K = {sel['periodic_every']}."
        )
    if not v1:
        tied = grid[(grid["cost"] - grid["cost"].min()).abs() < 1e-9]
        if len(tied) > 1:
            spread = "; ".join(f"{k} {', '.join(f'{x:g}' for x in sorted(tied[k].unique()))}" for k in keys)
            out[-1] += (
                f" {len(tied)} settings tie at the lowest cost ({spread}); the first in grid order was taken. "
                "A parameter that takes every value inside the tie has no effect on the tuning cost near the "
                "optimum, so its 'interior' choice is only a tie-break."
            )
    out += ["", "| Rank | " + " | ".join(keys) + " | Mean tuning cost |", "|---" * (len(keys) + 2) + "|"]
    for i, (_, r) in enumerate(grid.head(5).iterrows(), 1):
        out.append(f"| {i} | " + " | ".join(f"{r[k]:g}" for k in keys) + f" | {r['cost']:.1f} |")
    out += ["", "Selected: " + ", ".join(f"{k} = {v:g}" for k, v in sel["controller"].items()), ""]
    chk = path(*d, "policy_check.csv")
    if chk.exists() and not v1:
        pc = pd.read_csv(chk)
        cols = [c for c in ["cost", "decision_errors", "harmful_updates", "unnecessary_retrains"] if c in pc]
        cols += [c for c in ["verified_labels", "reviewed_items"] if c in pc]
        out += [
            "Frozen settings on the tuning scenarios (mean per tuning seed, summed over tuning scenarios):",
            "",
            "| Policy | " + " | ".join(AM_NAMES.get(c, c) if c != "cost" else "Operational cost" for c in cols) + " |",
            "|---" * (len(cols) + 1) + "|",
        ]
        for _, r in pc.iterrows():
            out.append(f"| {r.policy} | " + " | ".join(f"{r[c]:.1f}" for c in cols) + " |")
        out.append("")
    return out


def main():
    p = load_params()
    out = ["# Results", "", "Generated by `python -m shiftguard.report` from the files in `results/`.", ""]
    an_path = path("results", "amendment1", "analysis.json")
    an = json.loads(an_path.read_text()) if an_path.exists() else {}
    v1_runs = pd.read_csv(path(*V1, "stream", "stream_runs.csv"))
    v1_seeds = sorted(int(s) for s in v1_runs.seed.unique())
    out.append(
        "Two runs are reported side by side. **Amendment 1** (docs/AMENDMENT_1.md) answers the external "
        "reviews: it prices labels and reviews, adds stronger baselines, a label-budget rule, an artifact "
        f"check, leave-one-category-out and a second dataset, on fresh seeds {p['seeds'][0]}-{p['seeds'][-1]}. "
        f"**v1** (docs/PREREGISTRATION.md, seeds {v1_seeds[0]}-{v1_seeds[-1]}) is kept exactly as first "
        "reported, read from the archive in results/v1/. Nothing in v1 was re-run or re-analysed with "
        "hindsight."
    )
    out.append("")
    if an:
        out += amendment_sections(an, p)
    else:
        out += ["## Amendment 1", "", "Not run yet: results/amendment1/analysis.json is missing.", ""]

    stream_dir = ("results", "stream")
    st_path = path(*stream_dir, "stream_summary.csv")
    am_runs = pd.read_csv(path(*stream_dir, "stream_runs.csv")) if st_path.exists() else None
    if am_runs is not None and set(am_runs.seed.unique()) <= set(p["seeds"]):
        st = pd.read_csv(st_path)
        backbone = path(*stream_dir, "backbone.txt").read_text().strip()
        out += [
            f"## Amendment 1 production replay per scenario (backbone: {backbone})",
            "",
            "Mean ± 95% t-interval half-width over seeds 400-409. Decision errors = wrong automatic "
            "accept/reject decisions over the 24-batch stream (600 parts). Bal. acc. after change = balanced "
            "accuracy of the serving model on the held-out test split under the batch's conditions. Harmful "
            "update = a promotion that lowered that accuracy by more than 0.02.",
            "",
        ]
        main_pol = ["static", "drift_only", "drift_gate_m", "periodic_m", "shadow_m", "unc_review"]
        main_pol += ["shiftguard", "sg_budget"]
        for sc in [s for s in SUITE if s in set(st.scenario)]:
            out += [f"### {sc}", "", stream_table(st, sc, main_pol), ""]
        out += ["### Ablations on failed_update and contaminated", ""]
        abl = ["shiftguard"] + [q for q in AM_ORDER if q.startswith("sg_no") or q == "sg_naive_trigger"]
        for sc in ["failed_update", "contaminated"]:
            out += [f"#### {sc}", "", stream_table(st, sc, abl), ""]

    ck_path = path("results", "check", "check_runs.csv")
    if ck_path.exists():
        ck_seeds = sorted(int(s) for s in pd.read_csv(ck_path).seed.unique())
        if set(ck_seeds) <= set(p["seeds"]):
            out += check_section(pd.read_csv(path("results", "check", "check_summary.csv")), p, ck_seeds, True)
    out += tuning_section(p, ("results", "tuning"), "Amendment 1 controller tuning", v1=False)

    # ---- v1, kept as reported
    out += [
        "---",
        "",
        "# v1 results (seeds 300-309), kept as first reported",
        "",
        "Read from results/v1/. Cost here is the v1 cost (no price on labels or reviews). These numbers "
        "were produced before Amendment 1 and are not updated by it.",
        "",
    ]
    out += confirmatory_section(v1_runs, p)
    out += colab_section()
    out += exploratory_section(v1_runs, p)
    out += tuning_section(p, (*V1, "tuning"), "v1 controller tuning", v1=True)
    v1_st = pd.read_csv(path(*V1, "stream", "stream_summary.csv"))
    out += ["## v1 production replay per scenario", ""]
    for sc in SCENARIO_ORDER:
        out += [f"### {sc}", "", stream_table(v1_st, sc, ["static", "drift_only", "shiftguard"]), ""]
    if "heavy_blur" in set(v1_st.scenario):
        out += heavy_blur_section(v1_st, p)
    for sc in [s for s in NEW_FAMILIES if s in set(v1_st.scenario)]:
        out += [f"### {sc} (new shift family, pre-registered)", "", stream_table(v1_st, sc, POLICY_ORDER), ""]
    v1_chk = path(*V1, "check", "check_summary.csv")
    if v1_chk.exists():
        ck_seeds = sorted(int(s) for s in pd.read_csv(path(*V1, "check", "check_runs.csv")).seed.unique())
        out += check_section(pd.read_csv(v1_chk), p, ck_seeds)

    # ---- shared sections
    out += ["---", "", "# Data, offline baselines, registry, monitoring, latency", ""]
    audit = json.loads(path("results", "leakage_audit.json").read_text())
    s0 = audit["seeds"][f"seed_{p['seeds'][0]}"]
    out += [
        "## Data and leakage audit",
        "",
        f"- Images: {audit['n_images']} (VisA "
        + ", ".join(p["data"]["categories"])
        + f"); split for seed {p['seeds'][0]}: "
        + ", ".join(f"{k} {v}" for k, v in s0["split_sizes"].items()),
        "- Defects per split: " + ", ".join(f"{k} {v}" for k, v in s0["defects_per_split"].items()),
        f"- Near-duplicate rule: {audit['near_duplicate_rule']}; cross-split exact duplicates, all seeds: "
        f"{sum(int(v['cross_split_exact_duplicates']) for v in audit['seeds'].values())}; cross-split near "
        f"duplicates, all seeds: {sum(int(v['cross_split_near_duplicates']) for v in audit['seeds'].values())} "
        f"({len(audit['seeds'])} seeds checked)",
        "",
    ]
    off = pd.read_csv(path("results", "offline_summary.csv"))
    out += ["## Offline baselines (E1-E4): test split under each condition", "", offline_table(off), ""]

    reg_path = path("results", "registry_log.json")
    if reg_path.exists():
        reg = json.loads(reg_path.read_text())
        out += [
            f"## Model registry replay (failed_update, seed {reg.get('seed', p['seeds'][0])})",
            "",
            f"Seed rule: {reg.get('seed_rule', 'first confirmatory seed')}.",
            "",
        ]
        for e in reg["events"]:
            when = "start" if e.get("t") is None else f"batch {e['t']}"
            if e["event"] == "rollback":
                line = (
                    f"- {when}: rollback {e['from']} -> {e['to']} (champion alias back on registry version "
                    f"{e['registry_version']})"
                )
            elif e["event"] == "block":
                failed = [k for k, ok in e["gate"]["checks"].items() if not ok]
                line = f"- {when}: gate blocked {e['model']} (failed: {', '.join(failed)})"
            else:
                art = e.get("deployed_artifact")
                extra = f", deployed artifact {art}" if art and art != e["model"] else ""
                line = f"- {when}: {e['event']} {e['model']} (registry version {e.get('registry_version')}{extra})"
            out.append(line)
        out += [f"- final champion: version {reg['final_champion_version']}", ""]

    rel_path = path("results", "release.json")
    if rel_path.exists():
        rel = json.loads(rel_path.read_text())

        def gate_line(g: dict) -> str:
            return ", ".join(f"{k} {v['value']:.3f}{'' if v['ok'] else ' (fails)'}" for k, v in g["checks"].items())

        out += [
            "## Which model ships (release rule, post hoc)",
            "",
            f"Rule: {rel['rule']} (added {rel['rule_added']}; docs/RELEASE.md).",
            "",
            f"- registry champion, seed {rel['registry_seed']}: "
            f"{'passes' if rel['registry_champion_gate']['passed'] else 'fails'} the release gate "
            f"({gate_line(rel['registry_champion_gate'])})",
            f"- decision: {rel['decision']}",
            f"- shipped: {rel['shipped_model']} of seed {rel['shipped_seed']}, "
            f"{'passes' if rel['shipped_gate']['passed'] else 'fails'} ({gate_line(rel['shipped_gate'])})",
            "",
        ]

    diag_path = path("results", "diagnostics", "diagnostics.json")
    if diag_path.exists():
        dg = json.loads(diag_path.read_text())
        t = dg["cost_terms_shiftguard_minus"]["static"]
        out += [
            "## Where ShiftGuard's extra cost comes from (exploratory, not pre-registered)",
            "",
            "Read from the committed confirmatory runs by scripts/diagnostics.py; nothing refit. "
            "Mean per seed, ShiftGuard minus static, cost of each term:",
            "",
            "| Term | Count difference | Cost difference |",
            "|---|---|---|",
            *[f"| {k.replace('_', ' ')} | {v['count']:+.1f} | {v['cost']:+.1f} |" for k, v in t.items()],
            "",
            "| Scenario | Investigate rule share after the change | Promotions per run | "
            "Errors, drift_only - static (p) | Errors, shiftguard - static (p) |",
            "|---|---|---|---|---|",
        ]
        for scen, d in dg["decision_errors_by_scenario"].items():
            r5 = dg["rules_after_change"].get(scen, {}).get("R5", 0.0)
            pr = dg["shiftguard_per_scenario"][scen]["promotions"]
            a, b = d["drift_only_minus_static"], d["shiftguard_minus_static"]
            out.append(
                f"| {scen} | {r5:.2f} | {pr:.1f} | {a['mean_diff']:+.1f} ({a['p_exact']:.3f}) | "
                f"{b['mean_diff']:+.1f} ({b['p_exact']:.3f}) |"
            )
        out.append("")

    mon_path = path("results", "monitoring_summary.json")
    if mon_path.exists():
        mon = json.loads(mon_path.read_text())
        first = next(iter(mon["variants"].values()))
        big_key = next((k for k in first if k.startswith("windows_flagged_by_evidently_")), None)
        has_dc = "mean_domain_auc" in first
        hdr = "| Condition | Drift share, whole stream | Windows flagged (Evidently) | Windows flagged (controller) |"
        if big_key:
            hdr += f" {big_key.split('_')[-2]}-image windows flagged |"
        if has_dc:
            hdr += " Domain-classifier AUC | Windows flagged (domain classifier) |"
        out += [
            "## Drift monitoring: consistency check and independent check",
            "",
            f"KS share rule (controller and Evidently): {mon.get('rule', 'KS test per PCA column')}. A window is "
            f"{mon['window_size']} images (4 batches); 20 random windows per condition.",
            "",
            hdr,
            "|---" * (hdr.count("|") - 1) + "|",
        ]
        for v, d in mon["variants"].items():
            row = (
                f"| {v} | {d['evidently_drift_share_full_stream']:.2f} | {d['windows_flagged_by_evidently']:.2f} | "
                f"{d.get('windows_flagged_by_controller', float('nan')):.2f} |"
            )
            if big_key:
                row += f" {d[big_key]:.2f} |"
            if has_dc:
                row += f" {d['mean_domain_auc']:.2f} | {d['windows_flagged_by_domain_classifier']:.2f} |"
            out.append(row)
        out += [
            "",
            f"Evidently vs controller: {mon['evidently_vs_controller_agreement']:.2f} agreement. This is a "
            "consistency check only: both apply the same KS test and the same 50% share rule to the same PCA "
            "columns, so it checks the implementation, not the drift rule.",
        ]
        if has_dc:
            out += [
                "",
                f"Independent check (Amendment 1): {mon['domain_classifier_rule']}, reference = a same-size "
                "sample of training images. Agreement with the controller's drift flag: "
                f"{mon['domain_classifier_vs_controller_agreement']:.2f}. This uses all 768 dimensions and a "
                "different test, so agreement here is evidence about the drift rule, not just the code.",
            ]
        out.append("")

    for fname, title in (
        ("latency_runner.json", "Latency on the GitHub Actions runner (pretrained DINOv2 weights)"),
        ("latency.json", "Latency in the development container"),
    ):
        lat = path("results", fname)
        if not lat.exists():
            continue
        L = json.loads(lat.read_text())
        out += [f"## {title}", "", "| Component | ms/image |", "|---|---|"]
        for k, v in L.items():
            if k.endswith("_ms") and isinstance(v, (int, float)):
                out.append(f"| {k[:-3]} | {v:.2f} |")
        out += [
            "",
            f"DINOv2 weights: {L.get('dinov2_weights', 'n/a')}; CPU: {L.get('cpu', 'n/a')}, "
            f"{L.get('cpu_count')} cores, batch size 1.",
            "",
        ]

    path("docs", "RESULTS.md").write_text("\n".join(out))
    print("wrote docs/RESULTS.md")


if __name__ == "__main__":
    main()
