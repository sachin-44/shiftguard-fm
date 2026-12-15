"""LaTeX tables for the technical report, written only from the committed result files.

Run from the repository root:  python docs/paper/make_tables.py
Writes docs/paper/tables/*.tex, which the report \\input's. No number in the tables is typed by hand.
"""

import json
from pathlib import Path

import pandas as pd

R = Path("results")
OUT = Path("docs/paper/tables")
OUT.mkdir(parents=True, exist_ok=True)

NAMES = {
    "operational_cost": "Op.\\ cost",
    "decision_errors": "Errors",
    "harmful_updates": "Harmful upd.",
    "unnecessary_retrains": "Unneeded retr.",
    "verified_labels": "Verified labels",
    "reviewed_items": "Reviewed",
    "cost": "Cost (v1)",
}
ORDER = [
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


def tt(s: str) -> str:
    return "\\texttt{" + s.replace("_", "\\_") + "}"


def verdict(r: dict) -> str:
    v = r.get("verdict") or ""
    if v == "first better":
        return f"{tt(r['a'])} better"
    if v == "first worse":
        return f"{tt(r['a'])} worse"
    return v


def cmp_rows(rows: list[dict], holm: bool) -> list[str]:
    out = []
    for r in rows:
        cells = [
            f"{NAMES.get(r['metric'], r['metric'])}: {tt(r['a'])} $-$ {tt(r['b'])}",
            f"{r['mean_diff']:+.1f}",
            f"[{r['ci95_low']:+.1f}, {r['ci95_high']:+.1f}]",
            f"{r['seeds_first_lower']}/{r['n_seeds']}",
            f"{r['p_value']:.3f}",
        ]
        if holm:
            cells.append(f"{r['p_holm']:.3f}" if "p_holm" in r else "--")
        cells.append(verdict(r))
        out.append(" & ".join(cells) + " \\\\")
    return out


def comparison_table(rows: list[dict], name: str, holm: bool = True) -> None:
    head = "Comparison & Mean diff. & 95\\% CI & Lower & $p$ & " + ("Holm $p$ & " if holm else "") + "Verdict \\\\"
    spec = "lrrrr" + ("r" if holm else "") + "l"
    body = [f"\\begin{{tabular}}{{{spec}}}", "\\toprule", head, "\\midrule", *cmp_rows(rows, holm)]
    body += ["\\bottomrule", "\\end{tabular}"]
    (OUT / f"{name}.tex").write_text("\n".join(body) + "\n")


def totals_table(means: dict, stds: dict | None, metrics: list[str], name: str) -> None:
    pols = [q for q in ORDER if q in means[metrics[0]]]
    body = ["\\begin{tabular}{l" + "r" * len(metrics) + "}", "\\toprule"]
    body.append("Policy & " + " & ".join(NAMES[m] for m in metrics) + " \\\\")
    body.append("\\midrule")
    for pol in pols:
        cells = []
        for m in metrics:
            d = 0 if m in ("verified_labels", "reviewed_items") else 1
            v = f"{means[m][pol]:.{d}f}"
            if stds:
                v += f" $\\pm$ {stds[m][pol]:.{d}f}"
            cells.append(v)
        nm = tt(pol)
        if pol in ("shiftguard", "sg_budget"):
            nm = "\\textbf{" + nm + "}"
        body.append(nm + " & " + " & ".join(cells) + " \\\\")
        if pol == "unc_review" or pol == "sg_budget":
            body.append("\\midrule")
    body += ["\\bottomrule", "\\end{tabular}"]
    (OUT / f"{name}.tex").write_text("\n".join(body) + "\n")


an_path = R / "amendment1" / "analysis.json"
an = json.loads(an_path.read_text()) if an_path.exists() else {}
M6 = ["operational_cost", "decision_errors", "harmful_updates", "unnecessary_retrains", "verified_labels", "reviewed_items"]

if "confirmatory" in an:
    c = an["confirmatory"]
    comparison_table([c["primary"]], "am_primary", holm=False)
    comparison_table(c["secondary"], "am_secondary")
    totals_table(c["totals_mean"], c["totals_std"], M6, "am_totals")
if "pareto" in an:
    body = ["\\begin{tabular}{lrrrl}", "\\toprule", "Policy & Errors & Harmful & Labels & Front \\\\", "\\midrule"]
    order = {q: i for i, q in enumerate(ORDER)}
    for r in sorted(an["pareto"], key=lambda r: order.get(r["policy"], 99)):
        front = "yes" if not r["dominated_by"] else ""
        body.append(
            f"{tt(r['policy'])} & {r['decision_errors']:.1f} & {r['harmful_updates']:.2f} & "
            f"{r['verified_labels']:.0f} & {front} \\\\"
        )
    body += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "am_pareto.tex").write_text("\n".join(body) + "\n")
if "sensitivity" in an:
    body = ["\\begin{tabular}{rlrrr}", "\\toprule", "Price & Comparison & Mean diff. & 95\\% CI & $p$ \\\\"]
    body.append("\\midrule")
    for r in an["sensitivity"]:
        body.append(
            f"{r['price']:g} & {tt(r['a'])} $-$ {tt(r['b'])} & {r['mean_diff']:+.1f} & "
            f"[{r['ci95_low']:+.1f}, {r['ci95_high']:+.1f}] & {r['p_value']:.3f} \\\\"
        )
    body += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "am_sensitivity.tex").write_text("\n".join(body) + "\n")
if "loco" in an:
    lo = an["loco"]
    comparison_table(lo["family"], "loco_family")
    pc = pd.DataFrame(lo["per_category"])
    piv = pc.pivot_table(index="held_out", columns="policy", values="operational_cost")
    hu = pc.pivot_table(index="held_out", columns="policy", values="harmful_updates")
    pols = [q for q in ORDER if q in piv.columns]
    body = ["\\begin{tabular}{l" + "r" * len(pols) + "}", "\\toprule"]
    body.append("Held out & " + " & ".join(tt(q) for q in pols) + " \\\\")
    body.append("\\midrule")
    for cat, r in piv.iterrows():
        body.append(f"{cat} & " + " & ".join(f"{r[q]:.0f} ({hu.loc[cat, q]:.1f})" for q in pols) + " \\\\")
    body += ["\\bottomrule", "\\end{tabular}"]
    (OUT / "loco_per_category.tex").write_text("\n".join(body) + "\n")
if "external" in an:
    ex = an["external"]
    comparison_table(ex["family"], "ext_family")
    totals_table(ex["totals"], None, M6[:5], "ext_totals")

# v1, read from the archive with the v1 cost
v1 = json.loads((R / "v1" / "confirmatory.json").read_text())
for r in [v1["primary"], *v1["secondary"]]:
    r.setdefault("verdict", None)
    if r.get("verdict") == "ShiftGuard better":
        r["verdict"] = "first better"
    elif r.get("verdict") == "ShiftGuard worse":
        r["verdict"] = "first worse"
prim = dict(v1["primary"])
prim["verdict"] = "first better" if prim["p_value"] < 0.05 and prim["mean_diff"] < 0 else "inconclusive"
comparison_table([prim, *v1["secondary"]], "v1_confirmatory")
print("tables written:", sorted(p.name for p in OUT.glob("*.tex")))
