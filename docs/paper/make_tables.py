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
M6 = [
    "operational_cost",
    "decision_errors",
    "harmful_updates",
    "unnecessary_retrains",
    "verified_labels",
    "reviewed_items",
]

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

# ---- numbers quoted in the text, as LaTeX macros (never typed by hand)
mac: dict[str, str] = {}


def put(name: str, value) -> None:
    mac[name] = str(value)


p1 = v1["primary"]
put("vOnePrimMean", f"{p1['mean_diff']:.1f}")
put("vOnePrimLo", f"{p1['ci95_low']:.1f}")
put("vOnePrimHi", f"{p1['ci95_high']:.1f}")
put("vOnePrimP", f"{p1['p_value']:.3f}")
put("vOnePrimSeeds", p1["seeds_first_lower"])
sec = {(r["metric"], r["b"]): r for r in v1["secondary"]}
put("vOneErrStatic", f"{sec[('decision_errors', 'static')]['mean_diff']:.1f}")
put("vOneErrStaticHolm", f"{sec[('decision_errors', 'static')]['p_holm']:.2f}")
put("vOneCostStatic", f"{sec[('cost', 'static')]['mean_diff']:.1f}")
put("vOneCostStaticP", f"{sec[('cost', 'static')]['p_value']:.2f}")
v1runs = pd.read_csv(R / "v1" / "stream" / "stream_runs.csv")
lab = v1runs[v1runs.scenario.isin(v1["suite"])].groupby(["seed", "policy"]).verified_labels.sum()
lab = lab.groupby("policy").mean()
put("vOneLabelsSG", f"{lab['shiftguard']:,.0f}")
put("vOneLabelsStatic", f"{lab['static']:,.0f}")
put("vOneLabelsExtraPct", f"{100 * (lab['shiftguard'] / lab['static'] - 1):.0f}")

tsel = json.loads((R / "tuning" / "selected.json").read_text())
pcheck = pd.read_csv(R / "tuning" / "policy_check.csv").set_index("policy")
for pol, nm in (("static", "Static"), ("shiftguard", "SG"), ("sg_budget", "Budget"), ("unc_review", "Unc")):
    put(f"tune{nm}", f"{pcheck.loc[pol, 'operational_cost']:.0f}")
put("tuneSGLabels", f"{pcheck.loc['shiftguard', 'verified_labels']:,.0f}")
put("tuneStaticLabels", f"{pcheck.loc['static', 'verified_labels']:,.0f}")
put("tunePerfDrop", f"{tsel['controller']['perf_drop']:g}")
put("tuneK", tsel["periodic_every"])

mon = json.loads((R / "monitoring_summary.json").read_text())
lt = mon["variants"]["lighting"]
put("lightKS", f"{100 * lt['windows_flagged_by_controller']:.0f}")
put("lightDC", f"{100 * lt['windows_flagged_by_domain_classifier']:.0f}")
put("lightAUC", f"{lt['mean_domain_auc']:.2f}")
put("cleanAUC", f"{mon['variants']['clean']['mean_domain_auc']:.2f}")

if "loco" in an:
    fam = {(r["metric"], r["a"], r["b"]): r for r in an["loco"]["family"]}
    h = fam[("harmful_updates", "shiftguard", "drift_only")]
    c = fam[("operational_cost", "shiftguard", "static")]
    b = fam[("operational_cost", "sg_budget", "static")]
    put("locoHarmMean", f"{h['mean_diff']:.1f}")
    put("locoHarmCats", h["seeds_first_lower"])
    put("locoCostMean", f"{c['mean_diff']:+.0f}")
    put("locoCostWorse", c["n_seeds"] - c["seeds_first_lower"] - c["seeds_tied"])
    put("locoBudgetMean", f"{b['mean_diff']:+.0f}")
    put("locoMinHolm", f"{an['loco']['smallest_attainable_holm_p']:.3f}")

ck = R / "check" / "check_summary.csv"
if ck.exists():
    cs = pd.read_csv(ck).set_index(["contamination", "policy"])
    put("chkSGHalf", f"{cs.loc[(0.5, 'shiftguard'), 'decision_errors']:.1f}")
    put("chkDriftHalf", f"{cs.loc[(0.5, 'drift_only'), 'decision_errors']:.1f}")
    put("chkStaticHalf", f"{cs.loc[(0.5, 'static'), 'decision_errors']:.1f}")

if "confirmatory" in an:
    cf = an["confirmatory"]
    pr = cf["primary"]
    put("amPrimMean", f"{pr['mean_diff']:.1f}")
    put("amPrimLo", f"{pr['ci95_low']:.1f}")
    put("amPrimHi", f"{pr['ci95_high']:.1f}")
    put("amPrimP", f"{pr['p_value']:.3f}")
    put("amPrimSeeds", pr["seeds_first_lower"])
    put("amPrimVerdict", "yes" if pr["verdict"] == "first better" else "no")
    tm = cf["totals_mean"]
    for pol, nm in (("static", "Static"), ("shiftguard", "SG"), ("sg_budget", "Budget"), ("unc_review", "Unc")):
        put(f"amCost{nm}", f"{tm['operational_cost'][pol]:.0f}")
        put(f"amErr{nm}", f"{tm['decision_errors'][pol]:.0f}")
        put(f"amHarm{nm}", f"{tm['harmful_updates'][pol]:.1f}")
        put(f"amLab{nm}", f"{tm['verified_labels'][pol]:,.0f}")
    put("amRevUnc", f"{tm['reviewed_items']['unc_review']:.0f}")
    put("amRevStatic", f"{tm['reviewed_items']['static']:.0f}")
    put("amLabStaticX", f"{tm['verified_labels']['static']:,.0f}")
    sens0 = [r for r in an.get("sensitivity", []) if r["price"] == 0 and r["a"] == "shiftguard" and r["b"] == "static"]
    if sens0:
        put("amSensZero", f"{sens0[0]['mean_diff']:+.1f}")
        put("amSensZeroP", f"{sens0[0]['p_value']:.2f}")
    put("amHarmDriftOnly", f"{tm['harmful_updates']['drift_only']:.1f}")
    put("amCostDriftOnly", f"{tm['operational_cost']['drift_only']:.0f}")
    front = [r["policy"] for r in an.get("pareto", []) if not r["dominated_by"]]
    put("amFront", ", ".join("\\texttt{" + q.replace("_", "\\_") + "}" for q in front))
    n_conf = sum(r["verdict"] != "inconclusive" for r in cf["secondary"])
    put("amSecConfirmed", n_conf)
if "external" in an:
    ex = an["external"]
    fam = {(r["metric"], r["a"], r["b"]): r for r in ex["family"]}
    for key, nm in (
        (("harmful_updates", "shiftguard", "drift_only"), "Harm"),
        (("operational_cost", "shiftguard", "static"), "Cost"),
        (("operational_cost", "sg_budget", "static"), "Budget"),
    ):
        r = fam[key]
        put(f"ext{nm}Mean", f"{r['mean_diff']:+.1f}")
        put(f"ext{nm}Holm", f"{r['p_holm']:.3f}")
        v = r["verdict"]
        put(f"ext{nm}Verdict", "inconclusive" if v == "inconclusive" else f"{tt(r['a'])} {v.replace('first ', '')}")
    put("extDistinct", f"{100 * ex['distinct_image_share']:.0f}")

a2f = R / "amendment2" / "analysis.json"
if a2f.exists():
    a2 = json.loads(a2f.read_text())
    if "dinov2_vits14" in a2:
        d = a2["dinov2_vits14"]
        comparison_table([d["primary"], *d["family"], d["replication"]], "a2_dino_family")
        fam = {(r["metric"], r["a"], r["b"]): r for r in d["family"]}
        pr, rp = d["primary"], d["replication"]
        put("aTwoPrimMean", f"{pr['mean_diff']:.1f}")
        put("aTwoPrimLo", f"{pr['ci95_low']:.1f}")
        put("aTwoPrimHi", f"{pr['ci95_high']:.1f}")
        put("aTwoPrimP", f"{pr['p_value']:.3f}")
        put("aTwoPrimSeeds", pr["seeds_first_lower"])
        put("aTwoReplMean", f"{rp['mean_diff']:.1f}")
        put("aTwoReplP", f"{rp['p_value']:.3f}")
        for key, nm in (
            (("operational_cost", "sg_patience", "static"), "CostStatic"),
            (("operational_cost", "sg_patience", "unc_review"), "CostUnc"),
            (("operational_cost", "sg_patience", "sg_budget"), "CostBudget"),
            (("harmful_updates", "sg_patience", "drift_only"), "HarmDrift"),
            (("harmful_updates", "sg_patience", "shiftguard"), "HarmSG"),
            (("decision_errors", "sg_patience", "static"), "ErrStatic"),
        ):
            r = fam[key]
            put(f"aTwoD{nm}", f"{r['mean_diff']:+.1f}")
            put(f"aTwoD{nm}Holm", f"{r['p_holm']:.3f}")
            put(f"aTwoD{nm}Hi", f"{r['ci95_high']:+.1f}")
        put("aTwoSafety", "kept" if d["safety_kept"] else "not kept")
        tm = d["totals_mean"]
        for pol, nm in (
            ("static", "Static"),
            ("shiftguard", "SG"),
            ("sg_patience", "Pat"),
            ("unc_review", "Unc"),
            ("sg_budget", "Budget"),
        ):
            put(f"aTwoCost{nm}", f"{tm['operational_cost'][pol]:.0f}")
            put(f"aTwoLab{nm}", f"{tm['verified_labels'][pol]:,.0f}")
        put("aTwoInvSG", f"{tm['investigations']['shiftguard']:.0f}")
        put("aTwoInvPat", f"{tm['investigations']['sg_patience']:.0f}")
        s0 = [r for r in d["sensitivity"] if r["price"] == 0 and r["b"] == "static"][0]
        put("aTwoZeroStatic", f"{s0['mean_diff']:+.1f}")
        put("aTwoZeroStaticP", f"{s0['p_value']:.3f}")
        abl = [r for r in d["ablations_exploratory"] if r["metric"] in ("operational_cost", "harmful_updates")]
        comparison_table(abl, "a2_ablations", holm=False)
    if "clip_vitb16" in a2:
        c = a2["clip_vitb16"]
        comparison_table(c["family"], "a2_clip_family")
        tm = c["totals_mean"]
        for pol, nm in (
            ("static", "Static"),
            ("shiftguard", "SG"),
            ("sg_patience", "Pat"),
            ("drift_only", "Drift"),
            ("unc_review", "Unc"),
        ):
            put(f"aTwoClipCost{nm}", f"{tm['operational_cost'][pol]:.0f}")
            put(f"aTwoClipHarm{nm}", f"{tm['harmful_updates'][pol]:.1f}")
    ex = a2.get("external_exploratory")
    if ex:
        fam = {(r["metric"], r["a"], r["b"]): r for r in ex["comparisons"]}
        put("aTwoExtPatSG", f"{fam[('operational_cost', 'sg_patience', 'shiftguard')]['mean_diff']:+.1f}")
        put("aTwoExtPatStatic", f"{fam[('operational_cost', 'sg_patience', 'static')]['mean_diff']:+.1f}")

(OUT / "numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
print("macros:", len(mac))
