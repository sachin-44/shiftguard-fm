"""Stage `report`: turn the result files into the Markdown tables used by the README and report.

Every number in docs/RESULTS.md is read from a file the pipeline wrote; nothing is typed by hand.
"""

from __future__ import annotations

import json

import pandas as pd

from .config import load_params, path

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
        "### heavy_blur (pre-registered, held out)",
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
        "## Fresh test of the label-quality rule (pre-registered)",
        "",
        f"Seeds {', '.join(str(s) for s in c['seeds'])} (new splits and streams) and contamination "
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


def main():
    p = load_params()
    seeds = p["seeds"]
    seed_txt = ", ".join(str(s) for s in seeds)
    out = ["# Results", "", "Generated by `python -m shiftguard.report` from the files in `results/`.", ""]
    out.append(
        f"Values are mean ± 95% t-interval half-width over {len(seeds)} test seeds ({seed_txt}); "
        "each seed re-splits the data. Controller settings were chosen on separate tuning seeds "
        f"({', '.join(str(s) for s in p['tuning']['seeds'])}) with a different stream (see Controller tuning)."
    )
    out.append("")

    audit = json.loads(path("results", "leakage_audit.json").read_text())
    s0 = audit["seeds"]["seed_0"]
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
        + "; test, tuning and check seeds)",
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
            "## Controller tuning (separate from the test scenarios)",
            "",
            f"Settings were picked on tuning seeds {', '.join(str(x) for x in tc['seeds'])} "
            f"(different data splits from the test seeds), with a different stream: change at batch "
            f"{tc['stream']['change_at']} instead of {p['stream']['change_at']}, label contamination "
            f"{tc['stream']['contamination']} instead of {p['stream']['contamination']}, defect rate after the "
            f"prevalence change {tc['stream']['high_defect_rate']} instead of {p['stream']['high_defect_rate']}. "
            f"Cost = decision errors + {tc['cost']['harmful_update']} x harmful updates + "
            f"{tc['cost']['unnecessary_retrain']} x unneeded retrains, summed over the six scenarios. "
            f"{sel['n_configs']} settings were tried; the cheapest was frozen and only then run on the test seeds. "
            "The test scenarios were never used to choose anything.",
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
    out += ["## Ablations (E7)", ""]
    for sc in ["lighting", "blur", "contaminated", "failed_update"]:
        out += [f"### {sc}", "", stream_table(st, sc, POLICY_ORDER), ""]

    tot_pol = [q for q in POLICY_ORDER if q in set(st.policy)]
    totals = (
        st[st.policy.isin(tot_pol) & st.scenario.isin(SCENARIO_ORDER)]
        .groupby("policy")[["harmful_updates", "unnecessary_retrains", "decision_errors"]]
        .sum()
        .reindex(tot_pol)
    )
    out += [
        "## Totals across the six main scenarios (sum of per-scenario means; heavy_blur reported separately)",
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
    out += ["## Model registry replay (failed_update, seed 0)", ""]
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
        f"Agreement between Evidently and the controller's drift test: {mon['evidently_vs_controller_agreement']:.2f}",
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
