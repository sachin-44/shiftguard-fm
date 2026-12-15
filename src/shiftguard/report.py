"""Stage `report`: turn the result files into the Markdown tables used by the README and report.

Every number in docs/RESULTS.md is read from a file the pipeline wrote; nothing is typed by hand.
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


def per_seed_totals(runs: pd.DataFrame, scenarios: list[str], p: dict) -> pd.DataFrame:
    """One row per (seed, policy): each metric summed over the given scenarios."""
    w = p["tuning"]["cost"]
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
        "## Confirmatory result (pre-registered)",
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
    w = p["tuning"]["cost"]
    out += [
        "",
        f"Total cost = decision errors + {w['harmful_update']} x harmful updates + "
        f"{w['unnecessary_retrain']} x unneeded retrains (the cost declared for tuning).",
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
    path("results", "confirmatory.json").write_text(
        json.dumps(
            {
                "seeds": [int(s) for s in seeds],
                "suite": suite,
                "primary": prim,
                "secondary": [
                    {**c, "p_holm": a, "verdict": _verdict(a, c["mean_diff"])} for c, a in zip(sec, adj, strict=True)
                ],
            },
            indent=2,
        )
    )
    return out


def exploratory_section(runs: pd.DataFrame, p: dict) -> list[str]:
    out = [
        "## Exploratory comparisons (no claims)",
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
    runs = pd.read_csv(path("results", "stream", "stream_runs.csv"))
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


def check_section(ck: pd.DataFrame, p: dict) -> list[str]:
    c = p["check"]
    out = [
        "## Label-quality rule on the new seeds (exploratory)",
        "",
        f"Seeds {', '.join(str(s) for s in c['seeds'])} (the confirmatory seeds) and contamination "
        f"{' and '.join(f'{k:.0%}' for k in c['contamination'])}, fixed before the run; scenario "
        f"`{c['scenario']}`; thresholds frozen from tuning. Neither the rule nor any threshold was changed "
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


def main():
    p = load_params()
    seeds = p["seeds"]
    seed_txt = ", ".join(str(s) for s in seeds)
    out = ["# Results", "", "Generated by `python -m shiftguard.report` from the files in `results/`.", ""]
    out.append(
        f"Values are mean ± 95% t-interval half-width over {len(seeds)} confirmatory seeds ({seed_txt}); "
        "each seed re-splits the data. These seeds and the three new shift families were fixed in "
        "docs/PREREGISTRATION.md before the run and never used before. Controller settings were chosen on "
        f"separate tuning seeds ({', '.join(str(s) for s in p['tuning']['seeds'])}) with a different stream "
        "(see Controller tuning)."
    )
    out.append("")
    runs_all = pd.read_csv(path("results", "stream", "stream_runs.csv"))
    out += confirmatory_section(runs_all, p)
    out += colab_section()
    out += exploratory_section(runs_all, p)

    audit = json.loads(path("results", "leakage_audit.json").read_text())
    s0 = audit["seeds"][f"seed_{seeds[0]}"]
    out += [
        "## Data and leakage audit",
        "",
        f"- Images: {audit['n_images']} (VisA "
        + ", ".join(p["data"]["categories"])
        + "); split per seed: "
        + ", ".join(f"{k} {v}" for k, v in s0["split_sizes"].items()),
        "- Defects per split: " + ", ".join(f"{k} {v}" for k, v in s0["defects_per_split"].items()),
        f"- Near-duplicate rule: {audit['near_duplicate_rule']}; cross-split exact duplicates: "
        + ", ".join(str(audit["seeds"][s]["cross_split_exact_duplicates"]) for s in audit["seeds"])
        + "; cross-split near duplicates: "
        + ", ".join(str(audit["seeds"][s]["cross_split_near_duplicates"]) for s in audit["seeds"])
        + " (one value per seed: "
        + ", ".join(k.replace("seed_", "") for k in audit["seeds"])
        + "; confirmatory and tuning seeds)",
        "",
    ]

    off = pd.read_csv(path("results", "offline_summary.csv"))
    out += ["## Offline baselines (E1-E4): test split under each condition", "", offline_table(off), ""]

    sel_path = path("results", "tuning", "selected.json")
    if sel_path.exists():
        sel = json.loads(sel_path.read_text())
        grid = pd.read_csv(path("results", "tuning", "grid.csv"))
        tc = p["tuning"]
        out += [
            "## Controller tuning (separate seeds and stream settings)",
            "",
            f"Settings were picked on tuning seeds {', '.join(str(x) for x in tc['seeds'])} "
            f"(different data splits from the test seeds), with a different stream: change at batch "
            f"{tc['stream']['change_at']} instead of {p['stream']['change_at']}, label contamination "
            f"{tc['stream']['contamination']} instead of {p['stream']['contamination']}, defect rate after the "
            f"prevalence change {tc['stream']['high_defect_rate']} instead of {p['stream']['high_defect_rate']}. "
            f"Cost = decision errors + {tc['cost']['harmful_update']} x harmful updates + "
            f"{tc['cost']['unnecessary_retrain']} x unneeded retrains, summed over the six scenarios. "
            f"{sel['n_configs']} settings were tried; the cheapest was frozen and only then run on the "
            "confirmatory seeds. Honest history: the six main scenarios and the earlier test seeds (0 to 4) were "
            "seen while the controller rules were developed, so they are not clean test data. That is why the "
            "confirmatory run uses new seeds and three shift families no model or decision had seen.",
            "",
            "| Rank | " + " | ".join(k for k in sel["controller"]) + " | Mean tuning cost |",
            "|---" * (len(sel["controller"]) + 2) + "|",
        ]
        for i, (_, r) in enumerate(grid.head(5).iterrows(), 1):
            vals = " | ".join(str(r[k]) for k in sel["controller"])
            out.append(f"| {i} | {vals} | {r['cost']:.1f} |")
        out += ["", "Selected: " + ", ".join(f"{k} = {v}" for k, v in sel["controller"].items()), ""]
        chk = path("results", "tuning", "policy_check.csv")
        if chk.exists():
            pc = pd.read_csv(chk)
            out += [
                "Check of the label-quality rule (R2) on the tuning scenarios, frozen thresholds, mean over "
                "tuning seeds:",
                "",
                "| Policy | Decision errors (6 scenarios) | Harmful updates | Unneeded retrains | "
                "Contaminated: errors | Contaminated: harmful | Contaminated: unneeded retrains | "
                "Contaminated: blocked |",
                "|---" * 8 + "|",
            ]
            for _, r in pc.iterrows():
                name = f"**{r.policy}**" if r.policy == "shiftguard" else r.policy
                out.append(
                    f"| {name} | {r.decision_errors:.1f} | {r.harmful_updates:.2f} | {r.unnecessary_retrains:.2f} | "
                    f"{r.contaminated_decision_errors:.1f} | {r.contaminated_harmful_updates:.2f} | "
                    f"{r.contaminated_unnecessary_retrains:.2f} | {r.contaminated_blocked:.2f} |"
                )
            out.append("")

    st = pd.read_csv(path("results", "stream", "stream_summary.csv"))
    backbone = path("results", "stream", "backbone.txt").read_text().strip()
    out += [f"## Production replay (E5-E8), backbone: {backbone}", ""]
    out += [
        "Decision errors = wrong automatic accept/reject decisions over the 24-batch stream (600 parts). "
        "Bal. acc. after change = balanced accuracy of whichever model is serving, measured on the held-out "
        "test split under the batch's conditions (scoring only). Harmful update = a promotion that lowered "
        "that accuracy by more than 0.02.",
        "",
    ]
    main_pol = ["static", "drift_only", "shiftguard"]
    for sc in SCENARIO_ORDER:
        out += [f"### {sc}", "", stream_table(st, sc, main_pol), ""]
    if "heavy_blur" in set(st.scenario):
        out += heavy_blur_section(st, p)
    for sc in [s for s in NEW_FAMILIES if s in set(st.scenario)]:
        out += [f"### {sc} (new shift family, pre-registered)", "", stream_table(st, sc, POLICY_ORDER), ""]
    out += ["## Ablations (E7)", ""]
    for sc in ["lighting", "blur", "contaminated", "failed_update", "heavy_blur"]:
        out += [f"### {sc}", "", stream_table(st, sc, POLICY_ORDER), ""]

    tot_pol = [q for q in POLICY_ORDER if q in set(st.policy)]
    totals = (
        st[st.policy.isin(tot_pol) & st.scenario.isin(SCENARIO_ORDER)]
        .groupby("policy")[["harmful_updates", "unnecessary_retrains", "decision_errors"]]
        .sum()
        .reindex(tot_pol)
    )
    out += [
        "## Totals across the six main scenarios (exploratory; sum of per-scenario means)",
        "",
        "| Policy | Harmful updates | Unneeded retrains | Decision errors |",
        "|---|---|---|---|",
    ]
    for pol, r in totals.iterrows():
        name = f"**{pol}**" if pol == "shiftguard" else pol
        out.append(f"| {name} | {r.harmful_updates:.2f} | {r.unnecessary_retrains:.2f} | {r.decision_errors:.1f} |")
    out.append("")

    chk = path("results", "check", "check_summary.csv")
    if chk.exists():
        out += check_section(pd.read_csv(chk), p)

    reg = json.loads(path("results", "registry_log.json").read_text())
    out += [f"## Model registry replay (failed_update, seed {p['seeds'][0]})", ""]
    for e in reg["events"]:
        when = "start" if e.get("t") is None else f"batch {e['t']}"
        if e["event"] == "rollback":
            line = f"- {when}: rollback {e['from']} -> {e['to']} (champion alias back on registry version {e['registry_version']})"
        elif e["event"] == "block":
            failed = [k for k, ok in e["gate"]["checks"].items() if not ok]
            line = f"- {when}: gate blocked {e['model']} (failed: {', '.join(failed)})"
        else:
            art = e.get("deployed_artifact")
            extra = f", deployed artifact {art}" if art and art != e["model"] else ""
            line = f"- {when}: {e['event']} {e['model']} (registry version {e.get('registry_version')}{extra})"
        out.append(line)
    out += [f"- final champion: version {reg['final_champion_version']}", ""]

    mon = json.loads(path("results", "monitoring_summary.json").read_text())
    big_key = next(
        (k for k in next(iter(mon["variants"].values())) if k.startswith("windows_flagged_by_evidently_")), None
    )
    big_n = big_key.split("_")[-2] if big_key else None
    hdr = "| Condition | Drift share, whole stream | Mean drift share, one window | Windows flagged (Evidently) | Windows flagged (controller) |"
    if big_key:
        hdr += f" Windows of {big_n} images flagged |"
    out += [
        "## Evidently cross-check",
        "",
        f"Rule (same in Evidently and the controller): {mon.get('rule', 'KS test per PCA column')}. "
        f"A window is {mon['window_size']} images (4 batches); 20 random windows per condition.",
        "",
        hdr,
        "|---" * (hdr.count("|") - 1) + "|",
    ]
    for v, d in mon["variants"].items():
        row = (
            f"| {v} | {d['evidently_drift_share_full_stream']:.2f} | {d.get('mean_window_drift_share', float('nan')):.2f} | "
            f"{d['windows_flagged_by_evidently']:.2f} | {d.get('windows_flagged_by_controller', float('nan')):.2f} |"
        )
        if big_key:
            row += f" {d[big_key]:.2f} |"
        out.append(row)
    out += [
        "",
        f"Agreement between Evidently and the controller's drift test: {mon['evidently_vs_controller_agreement']:.2f}. "
        "This agreement is by construction: both apply the same per-column KS test and the same 50% share rule "
        "to the same PCA columns, so it checks the implementation, not that the drift rule is right.",
        "",
        "How to read this table: the KS test's power depends on sample size. The whole-stream column uses "
        "every stream image, so it shows the most a shift can move; a 100-image window has far fewer images, "
        "so the same shift crosses p < 0.05 on fewer columns. A shift that stays under the 50% rule even on "
        "the whole stream (as dimmer lighting does here) is too weak for this drift rule at any window size. "
        "This is a deliberate trade: a short window reacts within 4 batches but misses weak shifts. Weak "
        "shifts that do hurt accuracy are still caught by the controller's label-based performance check.",
        "",
    ]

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
