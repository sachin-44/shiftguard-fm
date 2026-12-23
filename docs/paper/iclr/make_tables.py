"""Write the Amendment 3 to 6 LaTeX tables of the ICLR-format paper from the committed analyses.

Reads results/amendment3/analysis.json to results/amendment6/analysis.json; copies numbers only.
Run from the repository root:  python docs/paper/iclr/make_tables.py
"""

import json
from pathlib import Path

OUT = Path("docs/paper/iclr")
A3 = json.loads(Path("results/amendment3/analysis.json").read_text())
A4 = json.loads(Path("results/amendment4/analysis.json").read_text())
A5 = json.loads(Path("results/amendment5/analysis.json").read_text())
A6 = json.loads(Path("results/amendment6/analysis.json").read_text())
A7 = json.loads(Path("results/amendment7/analysis.json").read_text())
A7_WORLD = {"m2ad_view": "M2AD camera", "m2ad_light": "M2AD lighting"}
_A8 = Path("results/amendment8/analysis.json")
A8 = json.loads(_A8.read_text()) if _A8.exists() else None
_A9 = Path("results/amendment9/analysis.json")
A9 = json.loads(_A9.read_text()) if _A9.exists() else None
_A10 = Path("results/amendment10/analysis.json")
A10 = json.loads(_A10.read_text()) if _A10.exists() else None
_A12 = Path("results/amendment12/analysis.json")
A12 = json.loads(_A12.read_text()) if _A12.exists() else None
_P12 = Path("results/amendment12/predictions.json")
P12 = json.loads(_P12.read_text()) if _P12.exists() else None
_A13 = Path("results/amendment13/analysis.json")
A13 = json.loads(_A13.read_text()) if _A13.exists() else None
_P13 = Path("results/amendment13/predictions.json")
P13 = json.loads(_P13.read_text()) if _P13.exists() else None
_A14 = Path("results/amendment14/analysis.json")
A14 = json.loads(_A14.read_text()) if _A14.exists() else None
_A16 = Path("results/amendment16/analysis.json")
A16 = json.loads(_A16.read_text()) if _A16.exists() else None
_A17 = Path("results/amendment17/analysis.json")
A17 = json.loads(_A17.read_text()) if _A17.exists() else None
_A18 = Path("results/amendment18/analysis.json")
A18 = json.loads(_A18.read_text()) if _A18.exists() else None
_A15 = Path("results/amendment15/analysis.json")
A15 = json.loads(_A15.read_text()) if _A15.exists() else None
A8_PART = {
    "visa_dinov2": "VisA, DINOv2",
    "visa_clip": "VisA, CLIP",
    "visa_siglip": "VisA, SigLIP",
    "ksdd2": "KSDD2, DINOv2",
    "mvtec2": "MVTec AD 2",
    "realiad": "Real-IAD",
    "m2ad_view": "M2AD camera",
    "m2ad_light": "M2AD lighting",
}
A6_PART = {"realiad": "Real-IAD", "visa": "VisA", "mvtec2": "MVTec AD 2", "ksdd2": "KSDD2"}
PART = {
    "dinov2_vits14": "DINOv2, VisA",
    "clip_vitb16": "CLIP, VisA",
    "siglip_vitb16": "SigLIP, VisA",
    "external": "DINOv2, MVTec AD 2",
}
METRIC = {"operational_cost": "Cost", "harmful_updates": "Harmful", "decision_errors": "Errors"}


def pol(p: str) -> str:
    return {"shiftguard": "SG"}.get(p, r"\pol{" + p.replace("_", r"\_") + "}")


def num(x: float, d: int = 1) -> str:
    s = f"{x:+.{d}f}" if round(x, d) != 0 else f"{0:.{d}f}"
    return "$" + s.replace("-", "-") + "$"


def p3(p: float) -> str:
    return f"{p:.3f}"[1:] if p < 1 else "1.000"


def verdict(r: dict, key: str) -> str:
    p = r.get(key, r["p_value"])
    if r["b"] == "shiftguard" and r["metric"] == "harmful_updates":
        return "safety kept" if r["ci95_high"] < A3["safety_margin"] else "safety not kept"
    if p >= 0.05:
        return "inconclusive"
    return "first better" if r["mean_diff"] < 0 else "first worse"


def line(stage: str, r: dict, key: str, note: str = "") -> str:
    cmp = f"{METRIC[r['metric']]}: {pol(r['a'])} $-$ {pol(r['b'])}{note}"
    return (
        f"{stage} & {cmp} & {num(r['mean_diff'])} & [{num(r['ci95_low'])}, {num(r['ci95_high'])}] & "
        f"{p3(r.get(key, r['p_value']))} & {r['seeds_first_lower']}/{r['n_seeds']} & {verdict(r, key)} \\\\"
    )


def tests() -> None:
    L = [
        r"\begin{tabular}{llrrrrl}",
        r"\toprule",
        r"Data & Metric: comparison & Mean & 95\% CI & $p$ & Lower & Verdict \\",
    ]
    L.append(r"\midrule")
    if "primary" in A3:
        L.append(line("DINOv2, VisA", A3["primary"], "p_value", " (primary)"))
    for r in A3.get("family", []):
        L.append(line(PART[r["part"]], r, "p_holm"))
    L.append(r"\cmidrule(l){2-7}")
    for r in A3.get("replication", []):
        L.append(line(PART[r["part"]], r, "p_value", " (repl.)"))
    L.append(r"\midrule")
    for r in A4["family"]:
        L.append(line("DINOv2, KSDD2", r, "p_holm"))
    L.append(r"\midrule")
    for r in A5["family"]:
        L.append(line("DINOv2, Real-IAD", r, "p_holm"))
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_tests_a34.tex").write_text("\n".join(L) + "\n")


def totals() -> None:
    pols = [
        "static",
        "unc_review",
        "drift_only",
        "drift_gate",
        "ddm",
        "ddm_gate",
        "shiftguard",
        "sg_patience",
        "sg_review",
    ]
    parts = [p for p in ("dinov2_vits14", "clip_vitb16", "siglip_vitb16", "external") if p in A3]
    cols = [(PART[p], A3[p]["totals_mean"]) for p in parts] + [
        ("DINOv2, KSDD2", A4["totals_mean"]),
        ("DINOv2, Real-IAD", A5["totals_mean"]),
    ]
    L = [r"\begin{tabular}{l" + "rr" * len(cols) + "}", r"\toprule"]
    L.append(" & " + " & ".join(r"\multicolumn{2}{c}{" + n + "}" for n, _ in cols) + r" \\")
    L.append(" & ".join([""] + ["cost & harm."] * len(cols)) + r" \\")
    L.append(r"\midrule")
    for p in pols:
        cells = []
        for _, t in cols:
            cost = t["operational_cost"]
            best = min(cost.get(q, 1e9) for q in pols)
            c = f"{cost[p]:.0f}" if p in cost else "--"
            if p in cost and cost[p] == best:
                c = r"\textbf{" + c + "}"
            cells += [c, f"{t['harmful_updates'][p]:.1f}" if p in cost else "--"]
        L.append(pol(p) + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_totals_a34.tex").write_text("\n".join(L) + "\n")


def figure() -> None:
    """Cost difference to never retraining (static), per policy and data set: a pgfplots bar chart."""
    pols = [
        ("unc_review", "widened review only"),
        ("drift_gate", "drift + gate"),
        ("ddm_gate", "DDM + gate"),
        ("shiftguard", "ShiftGuard"),
        ("sg_review", "sg\\_review"),
    ]
    parts = [p for p in ("dinov2_vits14", "clip_vitb16", "siglip_vitb16", "external") if p in A3]
    data = [(PART[p].replace(", VisA", "").replace("DINOv2, ", ""), A3[p]["totals_mean"]) for p in parts]
    data.append(("KSDD2", A4["totals_mean"]))
    data.append(("Real-IAD", A5["totals_mean"]))
    names = [n for n, _ in data]
    L = [
        r"\begin{tikzpicture}",
        r"\begin{axis}[ybar, width=\linewidth, height=4.6cm, bar width=4.2pt, ymajorgrids,",
        r"  grid style={line width=.1pt, draw=gray!30}, ylabel={cost $-$ \pol{static} per seed},",
        r"  symbolic x coords={" + ",".join(names) + "}, xtick=data, tick label style={font=\\scriptsize},",
        r"  label style={font=\scriptsize}, legend style={font=\tiny, at={(0.5,1.02)}, anchor=south,",
        r"  legend columns=-1, draw=none}, enlarge x limits=0.12, extra y ticks={0},",
        r"  extra y tick style={grid style={black, line width=.4pt}}]",
    ]
    shades = ["gray!35", "teal!45", "orange!55", "red!55", "blue!70"]
    for (q, label), col in zip(pols, shades, strict=True):
        pts = " ".join(f"({n},{t['operational_cost'][q] - t['operational_cost']['static']:.1f})" for n, t in data)
        L.append(r"\addplot[fill=" + col + ", draw=none] coordinates {" + pts + "};")
        L.append(r"\addlegendentry{" + label + "}")
    L += [r"\end{axis}", r"\end{tikzpicture}"]
    (OUT / "fig_cost_a34.tex").write_text("\n".join(L) + "\n")


def ablations() -> None:
    """Exploratory ablations of sg_review's parent (ShiftGuard) on seeds 700--709, per backbone."""
    rows = [
        ("sg_no_investigate", "no R5 (investigate)"),
        ("sg_no_abstain", "no review band"),
        ("sg_no_gate", "no gate"),
        ("sg_no_artifact_check", "no artifact check"),
        ("sg_naive_trigger", "naive trigger"),
        ("sg_no_rollback", "no rollback"),
    ]
    parts = [p for p in ("dinov2_vits14", "clip_vitb16", "siglip_vitb16") if p in A3]
    L = [r"\begin{tabular}{l" + "rr" * len(parts) + "}", r"\toprule"]
    L.append(" & " + " & ".join(r"\multicolumn{2}{c}{" + PART[p].replace(", VisA", "") + "}" for p in parts) + r" \\")
    L.append(" & ".join(["Removed from SG"] + ["cost & harm."] * len(parts)) + r" \\")
    L.append(r"\midrule")
    for a, label in rows:
        cells = []
        for p in parts:
            ab = {(r["a"], r["metric"]): r for r in A3[p]["ablations_exploratory"]}
            for m in ("operational_cost", "harmful_updates"):
                r = ab.get((a, m))
                cells.append(num(r["mean_diff"]) if r else "--")
        L.append(label + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_ablations_a34.tex").write_text("\n".join(L) + "\n")


def sensitivity() -> None:
    """sg_review minus static at other label/review prices and harmful-update weights (exploratory)."""
    parts = [p for p in ("dinov2_vits14", "clip_vitb16", "siglip_vitb16", "external") if p in A3]
    L = [r"\begin{tabular}{l" + "r" * len(parts) + "}", r"\toprule"]
    L.append(" & ".join(["Setting"] + [PART[p] for p in parts]) + r" \\")
    L.append(r"\midrule")
    for price in (0.0, 0.05, 0.2):
        cells = []
        for p in parts:
            r = next((x for x in A3[p]["sensitivity"] if x["price"] == price and x["b"] == "static"), None)
            cells.append(f"{num(r['mean_diff'])} ({r['seeds_first_lower']}/10)" if r else "--")
        L.append(f"label/review price {price:g}" + " & " + " & ".join(cells) + r" \\")
    for w in (0, 10, 50):
        cells = []
        for p in parts:
            r = next(
                (x for x in A3[p]["harm_weight_sensitivity"] if x["harmful_weight"] == w and x["a"] == "sg_review"),
                None,
            )
            cells.append(f"{num(r['mean_diff'])} ({r['seeds_first_lower']}/10)" if r else "--")
        L.append(f"harmful-update weight {w}" + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_sens_a34.tex").write_text("\n".join(L) + "\n")


def pct(x: float) -> str:
    return f"{100 * x:.1f}" + r"\%"


def a6() -> None:
    """Amendment 6: how often the combined drift trigger fires, and both declared families."""
    L = [
        r"\begin{tabular}{lrrrl}",
        r"\toprule",
        r"Data & Pre-change flagged & Post-change flagged & K-S rule alone & Declared check \\",
        r"\midrule",
    ]
    for d, b in A6["parts"].items():
        t = b["trigger"]
        chk = ("catches the change" if b["catches_camera_change"] else "misses the change") if d == "realiad" else ""
        chk += ("; " if chk else "") + ("too noisy" if b["too_noisy"] else "not noisy")
        L.append(
            f"{A6_PART[d]} & {pct(t['pre_change_flagged_share'])} & {pct(t['post_change_flagged_share'])} & "
            f"{pct(t['post_change_flagged_share_ks'])} & {chk} \\\\"
        )
    L += [r"\bottomrule", r"\end{tabular}", "", r"\vspace{4pt}", "", r"\begin{tabular}{llrrrrl}", r"\toprule"]
    L.append(r"Data & Metric: comparison & Mean & 95\% CI & $p$ & Lower & Verdict \\")
    L.append(r"\midrule")
    for r in A6["family_A"]:
        L.append(line("Real-IAD (A)", r, "p_holm"))
    L.append(r"\midrule")
    for r in A6["family_B"]:
        L.append(line(A6_PART[r["part"]] + " (B)", r, "p_holm"))
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_a6.tex").write_text("\n".join(L) + "\n")


def a7() -> None:
    """Amendment 7: the frozen check on M2AD (never seen), family C then family D."""
    L = [
        r"\begin{tabular}{lrrrrl}",
        r"\toprule",
        r"World & Pre-change flagged & Post-change flagged & K-S rule alone & $p$ (Holm) & Declared check \\",
        r"\midrule",
    ]
    for r in A7["family_C"]:
        t = A7["parts"][r["world"]]["trigger"]
        chk = ("catches the change" if r["catches_change"] else "misses the change") + (
            "; too noisy" if r["too_noisy"] else "; not noisy"
        )
        L.append(
            f"{A7_WORLD[r['world']]} & {pct(t['pre_change_flagged_share'])} & {pct(t['post_change_flagged_share'])} & "
            f"{pct(t['post_change_flagged_share_ks'])} & {r['p_holm']:.3f} & {chk} \\\\"
        )
    L += [r"\bottomrule", r"\end{tabular}", "", r"\vspace{4pt}", "", r"\begin{tabular}{llrrrrl}", r"\toprule"]
    L.append(r"World & Metric: comparison & Mean & 95\% CI & $p$ & Lower & Verdict \\")
    L.append(r"\midrule")
    for r in A7["family_D"]:
        L.append(line(A7_WORLD[r["world"]] + " (D)", r, "p_holm"))
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_a7.tex").write_text("\n".join(L) + "\n")


def a8() -> None:
    """Amendment 8: cost per run with and without the cost-aware review rule, harm on slow and
    partial changes, the trigger on them, then families E, F and G (Holm within each)."""
    L = [
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r" & \multicolumn{5}{c}{Cost per run, all scenarios} & \multicolumn{2}{c}{Harmful, slow+partial} & Flagged \\",
        r"\cmidrule(lr){2-6}\cmidrule(lr){7-8}",
        r"Part & \pol{static} & \pol{sg\_review} & \pol{static\_chow} & \pol{sg\_chow} & Saving & "
        r"\pol{drift\_only\_chow} & \pol{sg\_chow} & slow / partial \\",
        r"\midrule",
    ]
    for part, b in A8["parts"].items():
        m, n_sc = b["totals_mean"]["operational_cost"], len(b["per_scenario_cost"]["static"])
        h = b["totals_mean_slow_and_partial"]["harmful_updates"]
        t = b["trigger"]["mean_over_seeds"]
        c = [m[x] / n_sc for x in ("static", "sg_review", "static_chow", "sg_chow")]
        L.append(
            f"{A8_PART[part]} & "
            + " & ".join(f"{x:.1f}" for x in c)
            + f" & {pct(b['saving_share_sg_chow_vs_static'])} & "
            f"{h['drift_only_chow']:.1f} & {h['sg_chow']:.1f} & "
            f"{pct(t['post_gradual_flagged_share'])} / {pct(t['post_partial_flagged_share'])} \\\\"
        )
    L += [r"\bottomrule", r"\end{tabular}", "", r"\vspace{4pt}", "", r"\begin{tabular}{lrrrrrrrr}", r"\toprule"]
    L.append(
        r" & \multicolumn{2}{c}{E: cost, \pol{sg\_chow} $-$ \pol{static}} & \multicolumn{2}{c}{F: cost, slow+partial}"
        r" & \multicolumn{2}{c}{F: harmful vs \pol{drift\_only\_chow}} & \multicolumn{2}{c}{G: cost vs \pol{static\_chow}} \\"
    )
    L.append(r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}")
    L.append(r"Part & Mean & $p$ (Holm) & Mean & $p$ (Holm) & Mean & $p$ (Holm) & Mean & $p$ (Holm) \\")
    L.append(r"\midrule")
    fam = {}
    for k in ("family_E", "family_F", "family_G"):
        for r in A8[k]:
            fam[(k, r["part"], r["metric"])] = r
    for part in A8["parts"]:
        cells = []
        for k, met in (
            ("family_E", "operational_cost"),
            ("family_F", "operational_cost"),
            ("family_F", "harmful_updates"),
            ("family_G", "operational_cost"),
        ):
            r = fam[(k, part, met)]
            cells += [num(r["mean_diff"]), p3(r["p_holm"])]
        L.append(f"{A8_PART[part]} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_a8.tex").write_text("\n".join(L) + "\n")


def a9() -> None:
    """Amendment 9: cost per run of the rule alone and of the learning policies, then families H
    and I (Holm within each) and the share of changed scenarios whose extra cost under the rule
    exceeds one retrain."""
    L = [
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r" & \multicolumn{6}{c}{Cost per run, all scenarios} & Changes worth \\",
        r"\cmidrule(lr){2-7}",
        r"Part & \pol{static\_chow} & no labels & \pol{sg\_chow} & \pol{sg\_learn} & \pol{drift\_gate\_learn} & "
        r"\pol{periodic\_learn} & a retrain \\",
        r"\midrule",
    ]
    for part, b in A9["parts"].items():
        c = b["cost_per_run"]
        L.append(
            f"{A8_PART[part]} & {c['static_chow']:.1f} & {b['rule_without_labels_cost_per_run']:.1f} & "
            + " & ".join(f"{c[x]:.1f}" for x in ("sg_chow", "sg_learn", "drift_gate_learn", "periodic_learn"))
            + f" & {pct(b['ceiling']['share_of_changed_scenarios_above_retrain_price'])} \\\\"
        )
    L += [r"\bottomrule", r"\end{tabular}", "", r"\vspace{4pt}", "", r"\begin{tabular}{lrrrrrrrr}", r"\toprule"]
    L.append(
        r" & \multicolumn{2}{c}{H: cost vs \pol{static\_chow}} & \multicolumn{2}{c}{I: strong shifts}"
        r" & \multicolumn{2}{c}{I: cost vs \pol{periodic\_learn}} & \multicolumn{2}{c}{I: harmful vs \pol{drift\_gate\_learn}} \\"
    )
    L.append(r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}")
    L.append(r"Part & Mean & $p$ (Holm) & Mean & $p$ (Holm) & Mean & $p$ (Holm) & Mean & $p$ (Holm) \\")
    L.append(r"\midrule")
    fam = {}
    for k in ("family_H", "family_I"):
        for r in A9[k]:
            fam[(k, r["part"], r["scenarios"], r["metric"], r["b"])] = r
    for part in A9["parts"]:
        cells = []
        for key in (
            ("family_H", part, "all", "operational_cost", "static_chow"),
            ("family_I", part, "strong", "operational_cost", "static_chow"),
            ("family_I", part, "all", "operational_cost", "periodic_learn"),
            ("family_I", part, "all", "harmful_updates", "drift_gate_learn"),
        ):
            r = fam.get(key)
            cells += [num(r["mean_diff"]), p3(r["p_holm"])] if r else ["--", "--"]
        L.append(f"{A8_PART[part]} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_a9.tex").write_text("\n".join(L) + "\n")


def a10() -> None:
    """Amendment 10 (72-batch streams): cost per run, families J and K (Holm within each)."""
    L = [
        r"\begin{tabular}{lrrrrrrrrrr}",
        r"\toprule",
        r" & \multicolumn{4}{c}{Cost per run, all scenarios} & \multicolumn{2}{c}{J: cost vs \pol{static\_chow}}"
        r" & \multicolumn{2}{c}{K: strong shifts} & \multicolumn{2}{c}{K: unneeded retrains} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}",
        r"Part & \pol{static\_chow} & \pol{static\_free} & \pol{sg\_learn} & \pol{sg\_cost} & Mean & $p$ (Holm)"
        r" & Mean & $p$ (Holm) & Mean & $p$ (Holm) \\",
        r"\midrule",
    ]
    fam = {}
    for k in ("family_J", "family_K"):
        for r in A10[k]:
            fam[(k, r["part"], r["scenarios"], r["metric"])] = r
    for part, b in A10["parts"].items():
        c = b["cost_per_run"]
        cells = [f"{c[x]:.1f}" for x in ("static_chow", "static_free", "sg_learn", "sg_cost")]
        for key in (
            ("family_J", part, "all", "operational_cost"),
            ("family_K", part, "strong", "operational_cost"),
            ("family_K", part, "all", "unnecessary_retrains"),
        ):
            r = fam.get(key)
            cells += [num(r["mean_diff"]), p3(r["p_holm"])] if r else ["--", "--"]
        L.append(f"{A8_PART[part]} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_a10.tex").write_text("\n".join(L) + "\n")


def a12() -> None:
    """Amendment 12: the model's declared predictions at 144 batches against fresh-seed means, and family L."""
    L = [
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r" & & \multicolumn{3}{c}{\pol{sg\_cost} $-$ \pol{static\_chow}, per run} & \multicolumn{2}{c}{\pol{sg\_cost} $-$ \pol{static\_free}} & \multicolumn{2}{c}{Family L} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
        r"Part & Break-even & Predicted [95\% interval] & Observed & In & Predicted & Observed & Saving & $p$ (Holm) \\",
        r"\midrule",
    ]
    fam = {r["part"]: r for r in A12["family_L"]}
    for part, b in A12["parts"].items():
        pc, pf = b["prediction_checks"]["sg_cost-static_chow"], b["prediction_checks"]["sg_cost-static_free"]
        pr = P12["parts"][part]["sg_cost-static_chow"]
        be = f"{pr['break_even_batches']:.1f}" if pr["slope_per_batch"] < 0 else "never"
        lo, hi = pc["interval"]
        L.append(
            f"{A8_PART[part]} & {be} & {num(pc['predicted'])} [{num(lo)}, {num(hi)}] & {num(pc['observed_mean'])} & "
            f"{'yes' if pc['inside_interval'] else 'no'} & {num(pf['predicted'])} & {num(pf['observed_mean'])} & "
            f"{pct(b['saving_share_sg_cost_vs_static_chow'])} & {p3(fam[part]['p_holm'])} \\\\"
        )
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_a12.tex").write_text("\n".join(L) + "\n")


def a13() -> None:
    """Amendment 13: the refitted model's declared predictions at 216 batches against fresh-seed means, and family M."""
    L = [
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r" & \multicolumn{4}{c}{\pol{sg\_cost} $-$ \pol{static\_chow}, per run} & \multicolumn{2}{c}{\pol{sg\_cost} $-$ \pol{static\_free}} & \multicolumn{2}{c}{Family M} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
        r"Part & Predicted [95\% interval] & Width (A12) & Observed & In & Predicted & Observed & Saving & $p$ (Holm) \\",
        r"\midrule",
    ]
    fam = {r["part"]: r for r in A13["family_M"]}
    for part, b in A13["parts"].items():
        pc, pf = b["prediction_checks"]["sg_cost-static_chow"], b["prediction_checks"]["sg_cost-static_free"]
        lo, hi = pc["interval"]
        o12 = P12["parts"][part]["sg_cost-static_chow"]["prediction_interval_95"]
        L.append(
            f"{A8_PART[part]} & {num(pc['predicted'])} [{num(lo)}, {num(hi)}] & {hi - lo:.1f} ({o12[1] - o12[0]:.1f}) & "
            f"{num(pc['observed_mean'])} & {'yes' if pc['inside_interval'] else 'no'} & {num(pf['predicted'])} & "
            f"{num(pf['observed_mean'])}{'' if pf['inside_interval'] else '*'} & {pct(b['saving_share_sg_cost_vs_static_chow'])} & {p3(fam[part]['p_holm'])} \\\\"
        )
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_a13.tex").write_text("\n".join(L) + "\n")


def a14() -> None:
    """Amendment 14: learning-curve and linear predictions at 216 batches against fresh-seed means, and family N."""
    L = [
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r" & \multicolumn{5}{c}{\pol{sg\_cost} $-$ \pol{static\_chow}, per run} & \multicolumn{2}{c}{Family N} \\",
        r"\cmidrule(lr){2-6}\cmidrule(lr){7-8}",
        r"Part & Observed & Learning curve [95\% interval] & In & Linear & In & Saving & $p$ (Holm) \\",
        r"\midrule",
    ]
    fam = {r["part"]: r for r in A14["family_N"]}
    for part, b in A14["parts"].items():
        c = b["prediction_checks"]["sg_cost-static_chow"]
        lc, li = c["learning_curve"], c["linear"]
        lo, hi = lc["interval"]
        L.append(
            f"{A8_PART[part]} & {num(c['observed_mean'])} & {num(lc['predicted'])} [{num(lo)}, {num(hi)}] & "
            f"{'yes' if lc['inside_interval'] else 'no'} & {num(li['predicted'])} & {'yes' if li['inside_interval'] else 'no'} & "
            f"{pct(b['saving_share_sg_cost_vs_static_chow'])} & {p3(fam[part]['p_holm'])} \\\\"
        )
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_a14.tex").write_text("\n".join(L) + "\n")


def a15() -> None:
    """Amendment 15: per-deployment early-warning predictions at 288 batches, part means and family O."""
    L = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r" & \multicolumn{4}{c}{\pol{sg\_cost} $-$ \pol{static\_chow}, per run} & & Family O \\",
        r"\cmidrule(lr){2-5}",
        r"Part & Observed & Predicted [95\% interval] & In & Deployments in & Spearman & $p$ (Holm) \\",
        r"\midrule",
    ]
    fam = {r["part"]: r for r in A15["family_O"]}
    for part, b in A15["parts"].items():
        lo, hi = b["interval"]
        rho = "--" if b["spearman_per_seed"] is None else f"${b['spearman_per_seed']:+.2f}$".replace("+", "")
        L.append(
            f"{A8_PART[part]} & {num(b['observed_mean'])} & {num(b['predicted_mean'])} [{num(lo)}, {num(hi)}] & "
            f"{'yes' if b['inside_interval'] else 'no'} & {b['per_seed_inside']}/{b['n_seeds']} & {rho} & {p3(fam[part]['p_holm'])} \\\\"
        )
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_a15.tex").write_text("\n".join(L) + "\n")


def a1617() -> None:
    """Amendments 16 and 17: how to adapt after a confirmed shift, with compute and registry cost."""
    names = {
        "static": "Frozen head, no adaptation",
        "refit": "Frozen head refitted (ShiftGuard)",
        "lora": "LoRA rank 8",
        "full": "Full fine-tuning",
        "zeroshot": "CLIP zero-shot prompts",
    }
    L = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r" & \multicolumn{3}{c}{A16: default recipes, seeds 1900--1904} & \multicolumn{1}{c}{A17: tuned, 1905--1909} & & \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-5}",
        r"Method & BA clean & BA shifted & CPU s & BA shifted & Params & MB/version \\",
        r"\midrule",
    ]
    b17 = (A17 or {}).get("by_method", {})
    for m, v in A16["by_method"].items():
        t = f"{b17[m]['ba_shifted']:.3f}" if m in b17 else "--"
        L.append(
            f"{names[m]} & {v['ba_clean']:.3f} & {v['ba_shifted']:.3f} & {v['cpu_seconds']:,.0f} & {t} & "
            f"{int(v['trainable_params']):,} & {v['artifact_mb']:.3f} \\\\"
        )
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_a16.tex").write_text("\n".join(L) + "\n")


def a18() -> None:
    """Amendment 18: label-free self-training, gated and ungated, against verified refits (240 units)."""
    names = {
        "no_update": "No update",
        "selftrain": "Label-free self-training",
        "selftrain_gated": "Label-free, gated (120 verified)",
        "refit": "Verified refit, ungated",
        "refit_gated": "Verified refit, gated (ShiftGuard)",
    }
    L = [
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Response & BA shifted & Recall shifted & Harmful updates & Labels & Cost \\",
        r"\midrule",
    ]
    for k in ("no_update", "selftrain", "selftrain_gated", "refit", "refit_gated"):
        v = A18["by_policy"][k]
        L.append(
            f"{names[k]} & {v['ba_shifted']:.3f} & {v['recall_shifted']:.3f} & {v['harmful_n']} ({100 * v['harmful_share']:.1f}\\%) & "
            f"{v['labels']:.0f} & {v['cost']:.1f} \\\\"
        )
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_a18.tex").write_text("\n".join(L) + "\n")


def a19() -> None:
    """Amendment 19: the risk-tiered gate against no gate and the full gate (fresh seeds 2100-2109)."""
    A19 = json.loads(Path("results/amendment19/analysis.json").read_text())
    names = {
        "no_update": "No update",
        "never_gate": "Deploy every candidate",
        "always_gate": "Gate every candidate",
        "tiered": r"Risk-tiered gate ($\tau=0.20$)",
    }
    L = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r" & \multicolumn{3}{c}{Cost by candidate source} & & & \\",
        r"Policy & Clean & Noisy & Label-free & Harmful & Labels & Cost \\",
        r"\midrule",
    ]
    for k in ("no_update", "never_gate", "always_gate", "tiered"):
        v, s = A19["by_policy"][k], A19["by_source"]
        L.append(
            f"{names[k]} & {s['clean'][k]['cost']:.1f} & {s['noisy'][k]['cost']:.1f} & {s['selftrain'][k]['cost']:.1f} & "
            f"{v['harmful_n']} ({100 * v['harmful_share']:.1f}\\%) & {v['labels']:.0f} & {v['cost']:.1f} \\\\"
        )
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_a19.tex").write_text("\n".join(L) + "\n")


def a20() -> None:
    """Amendment 20: the three-tier gate on simulated (VisA) and real shifts (fresh seeds 2200-2209)."""
    A20 = json.loads(Path("results/amendment20/analysis.json").read_text())
    names = {
        "no_update": "No update",
        "never_gate": "Deploy every candidate",
        "always_gate": "Gate every candidate",
        "tiered": r"Tiered gate (Amendment~19)",
        "three_tier": r"Three-tier gate ($r=0.25$)",
    }
    L = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r" & \multicolumn{3}{c}{Simulated shifts (VisA)} & \multicolumn{3}{c}{Real shifts} \\",
        r"Policy & Harmful & Labels & Cost & Harmful & Labels & Cost \\",
        r"\midrule",
    ]
    for k in ("no_update", "never_gate", "always_gate", "tiered", "three_tier"):
        cells = []
        for st in ("visa", "real"):
            v = A20["by_setting"][st][k]
            cells += [f"{100 * v['harmful_share']:.1f}\\%", f"{v['labels']:.0f}", f"{v['cost']:.1f}"]
        L.append(names[k] + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_a20.tex").write_text("\n".join(L) + "\n")


def a21() -> None:
    """Amendment 21: label budgets on real shifts and the calibrated label-noise check (fresh seeds 2300-2309)."""
    A21 = json.loads(Path("results/amendment21/analysis.json").read_text())
    rc, vs = A21["by_setting_source"]["real/clean"], A21["by_setting"]["visa"]
    names = {
        "no_update": "No update",
        "never_gate": "Deploy every candidate",
        "always_gate": "Gate, absolute noise check",
        "gain_gate": "Gate, no noise check",
        "calibrated_gate": "Gate, calibrated noise check",
    }
    L = [
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r" & \multicolumn{2}{c}{VisA, all sources} & \multicolumn{3}{c}{Real, correct labels: BA gain (cost)} \\",
        r"Policy & Harmful & Cost & 200 & 1{,}000 & 4{,}000 \\",
        r"\midrule",
    ]
    for k in ("no_update", "never_gate", "always_gate", "gain_gate", "calibrated_gate"):
        v = vs[f"{k}@200"]
        cells = [f"{100 * v['harmful_share']:.1f}\\%", f"{v['cost']:.1f}"]
        for n in (200, 1000, 4000):
            r = rc[f"{k}@{n}"]
            cells.append(f"{r['ba_gain_vs_no_update']:+.3f} ({r['cost']:.0f})")
        L.append(names[k] + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_a21.tex").write_text("\n".join(L) + "\n")


def a22() -> None:
    """Amendment 22: the unified gate against earlier gates, simulated and real shifts (fresh seeds 2400-2409)."""
    A22 = json.loads(Path("results/amendment22/analysis.json").read_text())
    names = {
        "no_update": "No update",
        "never_gate": "Deploy every candidate",
        "always_gate": "Gate, absolute noise check",
        "three_tier": "Three-tier gate (A20)",
        "calibrated_gate": "Calibrated gate (A21)",
        "unified": "Unified gate (A22)",
    }
    L = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r" & \multicolumn{3}{c}{Simulated shifts (VisA)} & \multicolumn{3}{c}{Real shifts} \\",
        r"Policy & Harmful & Labels & Cost & Harmful & Labels & Cost \\",
        r"\midrule",
    ]
    for k in names:
        cells = []
        for st in ("visa", "real"):
            v = A22["by_setting"][st][k]
            cells += [f"{100 * v['harmful_share']:.1f}\\%", f"{v['labels']:.0f}", f"{v['cost']:.1f}"]
        L.append(names[k] + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_a22.tex").write_text("\n".join(L) + "\n")


def a23() -> None:
    """Amendment 23: the certified gate and its guarantee (fresh seeds 2500-2509)."""
    A23 = json.loads(Path("results/amendment23/analysis.json").read_text())
    names = {
        "never_gate": "Deploy every candidate",
        "always_gate": "ShiftGuard gate (tuned)",
        "three_tier": "Three-tier gate (A20)",
        "calibrated_gate": "Calibrated gate (A21)",
        "certified_exact": "Certified, exact bound",
        "certified_bootstrap": "Certified, bootstrap bound",
    }
    L = [
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Promoted when not better} & \multicolumn{3}{c}{VisA} \\",
        r"Policy & Rate & 95\% upper & Harmful & BA & Cost \\",
        r"\midrule",
    ]
    for k, nm in names.items():
        g = A23["guarantee"].get(f"all/{k}")
        v = A23["by_setting"]["visa"][k]
        rate = "1.000" if g is None else f"{g['rate']:.3f}"
        up = "--" if g is None else f"{g['upper95']:.3f}"
        L.append(
            f"{nm} & {rate} & {up} & {100 * v['harmful_share']:.1f}\\% & {v['ba_shifted']:.3f} & {v['cost']:.1f} \\\\"
        )
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_a23.tex").write_text("\n".join(L) + "\n")


def a25() -> None:
    """Amendment 25: the sign-flip certified gate at nominal 0.025 (fresh seeds 2700-2719)."""
    A25 = json.loads(Path("results/amendment25/analysis.json").read_text())
    names = {
        "never_gate": "Deploy every candidate",
        "always_gate": "ShiftGuard gate (tuned)",
        "three_tier": "Three-tier gate (A20)",
        "calibrated_gate": "Calibrated gate (A21)",
        "certified_exact": "Certified, exact bound",
        "certified_bootstrap": "Certified, bootstrap bound",
        "certified_signflip": "Certified, sign-flip test",
    }
    L = [
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Promoted when not better} & \multicolumn{3}{c}{VisA} \\",
        r"Policy & Rate & 95\% upper & Harmful & BA & Cost \\",
        r"\midrule",
    ]
    for k, nm in names.items():
        g = A25["guarantee"].get(f"all/{k}")
        v = A25["by_setting"]["visa"][k]
        rate = "1.000" if g is None else f"{g['rate']:.3f}"
        up = "--" if g is None else f"{g['upper95']:.3f}"
        L.append(
            f"{nm} & {rate} & {up} & {100 * v['harmful_share']:.1f}\\% & {v['ba_shifted']:.3f} & {v['cost']:.1f} \\\\"
        )
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_a25.tex").write_text("\n".join(L) + "\n")


def a24() -> None:
    """Amendment 24: the certified gate inside the streaming controller (fresh seeds 2600-2609)."""
    A24 = json.loads(Path("results/amendment24/analysis.json").read_text())
    names = {
        "static_chow": "Never retrain (review rule)",
        "drift_only_chow": "Retrain on every alarm, no gate",
        "drift_gate_chow": "Retrain on alarm, tuned gate",
        "drift_gate_chow_cert": "Retrain on alarm, certified gate",
        "sg_chow": "ShiftGuard, tuned gate",
        "sg_chow_cert": "ShiftGuard, certified gate",
    }
    L = [r"\begin{tabular}{lrrrr}", r"\toprule", r"Policy & Cost & Harmful & Promotions & Blocked \\", r"\midrule"]
    for k, nm in names.items():
        v = A24["by_policy"][k]
        L.append(
            f"{nm} & {v['operational_cost']:.1f} & {v['harmful_updates']:.3f} & {v['promotions']:.2f} & {v['blocked']:.2f} \\\\"
        )
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_a24.tex").write_text("\n".join(L) + "\n")


def a26() -> None:
    """Amendment 26: CLEAR-10's ten-year stream (fresh seeds 2800-2809, seven unseen classes)."""
    A26 = json.loads(Path("results/amendment26/analysis.json").read_text())
    names = {
        "no_update": "No update",
        "always_update": "Update every period",
        "tuned_gate": "ShiftGuard gate",
        "certified_gate": "Certified gate",
    }
    conds = ("full/clean", "full/noisy", "small/clean", "small/noisy")
    L = [
        r"\begin{tabular}{l" + "rrr" * len(conds) + "}",
        r"\toprule",
        " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{c}}}" for c in conds) + r" \\",
        "Policy" + " & BA & Harm & Cost" * len(conds) + r" \\",
        r"\midrule",
    ]
    for k, nm in names.items():
        cells = []
        for c in conds:
            v = A26["by_condition"][c][k]
            cells += [f"{v['ba']:.3f}", f"{v['harmful']:.2f}", f"{v['cost']:.0f}"]
        L.append(nm + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_a26.tex").write_text("\n".join(L) + "\n")


def a27() -> None:
    """Amendment 27: CLEAR-10, update only when the drift test fires (fresh seeds 2900-2909)."""
    A27 = json.loads(Path("results/amendment27/analysis.json").read_text())
    names = {
        "no_update": "No update",
        "always_update": "Update every period",
        "tuned_gate": "Gate every period",
        "drift_only": "Drift fires, no gate",
        "drift_gate": "ShiftGuard (drift fires, gated)",
    }
    conds = ("full/clean", "full/noisy", "small/clean", "small/noisy")
    L = [
        r"\begin{tabular}{l" + "rr" * len(conds) + "}",
        r"\toprule",
        " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{c}}}" for c in conds) + r" \\",
        "Policy" + " & Cost & Harm" * len(conds) + r" \\",
        r"\midrule",
    ]
    for k, nm in names.items():
        cells = []
        for c in conds:
            v = A27["by_condition"][c][k]
            cells += [f"{v['cost']:.0f}", f"{v['harmful']:.2f}"]
        L.append(nm + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_a27.tex").write_text("\n".join(L) + "\n")


def a28() -> None:
    """Amendment 28: Amendment 27 with CLIP features on CLEAR-10 (fresh seeds 3000-3009)."""
    A28 = json.loads(Path("results/amendment28/analysis.json").read_text())
    names = {
        "no_update": "No update",
        "always_update": "Update every period",
        "tuned_gate": "Gate every period",
        "drift_only": "Drift fires, no gate",
        "drift_gate": "ShiftGuard (drift fires, gated)",
    }
    conds = ("full/clean", "full/noisy", "small/clean", "small/noisy")
    L = [
        r"\begin{tabular}{l" + "rr" * len(conds) + "}",
        r"\toprule",
        " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{c}}}" for c in conds) + r" \\",
        "Policy" + " & Cost & Harm" * len(conds) + r" \\",
        r"\midrule",
    ]
    for k, nm in names.items():
        cells = []
        for c in conds:
            v = A28["by_condition"][c][k]
            cells += [f"{v['cost']:.0f}", f"{v['harmful']:.2f}"]
        L.append(nm + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_a28.tex").write_text("\n".join(L) + "\n")


def a29() -> None:
    """Amendment 29: CLEAR-10, the cost-aware trigger (fresh seeds 3100-3109)."""
    A29 = json.loads(Path("results/amendment29/analysis.json").read_text())
    names = {
        "no_update": "No update",
        "always_update": "Update every period",
        "tuned_gate": "Gate every period",
        "drift_only": "Drift fires, no gate",
        "drift_gate": "ShiftGuard (drift fires, gated)",
        "cost_gate": "ShiftGuard, cost-aware",
    }
    conds = ("full/clean", "full/noisy", "small/clean", "small/noisy")
    L = [
        r"\begin{tabular}{l" + "rr" * len(conds) + "}",
        r"\toprule",
        " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{c}}}" for c in conds) + r" \\",
        "Policy" + " & Cost & Harm" * len(conds) + r" \\",
        r"\midrule",
    ]
    for k, nm in names.items():
        cells = []
        for c in conds:
            v = A29["by_condition"][c][k]
            cells += [f"{v['cost']:.0f}", f"{v['harmful']:.2f}"]
        L.append(nm + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_a29.tex").write_text("\n".join(L) + "\n")


def a30() -> None:
    """Amendment 30: WCS camera traps 2008-2013, Amendments 27 to 29 repeated (fresh seeds 3200-3209)."""
    A30 = json.loads(Path("results/amendment30/analysis.json").read_text())
    names = {
        "no_update": "No update",
        "always_update": "Update every period",
        "tuned_gate": "Gate every period",
        "drift_only": "Drift fires, no gate",
        "drift_gate": "ShiftGuard (drift fires, gated)",
        "cost_gate": "ShiftGuard, cost-aware",
    }
    conds = ("full/clean", "full/noisy", "small/clean", "small/noisy")
    L = [
        r"\begin{tabular}{l" + "rr" * len(conds) + "}",
        r"\toprule",
        " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{c}}}" for c in conds) + r" \\",
        "Policy" + " & Cost & Harm" * len(conds) + r" \\",
        r"\midrule",
    ]
    for k, nm in names.items():
        cells = []
        for c in conds:
            v = A30["by_condition"][c][k]
            cells += [f"{v['cost']:.0f}", f"{v['harmful']:.2f}"]
        L.append(nm + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_a30.tex").write_text("\n".join(L) + "\n")


def nn_design() -> None:
    """Amendment 6 design record (VisA tuning seeds 100-102): share of checks flagged, never-update policy."""
    D = json.loads(Path("results/amendment6/design_tuning_seeds.json").read_text())
    sc = ["stable", "lighting", "prevalence", "blur", "contaminated", "failed_update", "heavy_blur", "noise"]
    L = [r"\begin{tabular}{l" + "r" * (len(sc) + 1) + "}", r"\toprule"]
    L.append("Test & Pre & " + " & ".join(r"\textit{" + x.replace("_", " ") + "}" for x in sc) + r" \\")
    L.append(r"\midrule")
    for k, v in D.items():
        if not isinstance(v, dict):
            continue
        name = "K-S rule" if k == "ks" else k.replace("_", " ").replace("a0.", r"$\alpha$=0.")
        if k == D["chosen"]:
            name = r"\textbf{" + name + " (chosen)}"
        post = v["post_change_alarm_share"]
        L.append(f"{name} & {v['pre_change_alarm_share']:.3f} & " + " & ".join(f"{post[x]:.2f}" for x in sc) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_nn_design.tex").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    tests()
    totals()
    figure()
    ablations()
    sensitivity()
    print("wrote tab_tests_a34.tex, tab_totals_a34.tex, fig_cost_a34.tex, tab_ablations_a34.tex, tab_sens_a34.tex")
    a6()
    nn_design()
    a7()
    if A8:
        a8()
    if A9:
        a9()
    if A10:
        a10()
    if A12 and P12:
        a12()
    if A13 and P13 and P12:
        a13()
    if A14:
        a14()
    if A15:
        a15()
    if A16:
        a1617()
    if A18:
        a18()
    if Path("results/amendment19/analysis.json").exists():
        a19()
    if Path("results/amendment20/analysis.json").exists():
        a20()
    if Path("results/amendment21/analysis.json").exists():
        a21()
    if Path("results/amendment22/analysis.json").exists():
        a22()
    if Path("results/amendment23/analysis.json").exists():
        a23()
    if Path("results/amendment24/analysis.json").exists():
        a24()
    if Path("results/amendment25/analysis.json").exists():
        a25()
    if Path("results/amendment26/analysis.json").exists():
        a26()
    if Path("results/amendment27/analysis.json").exists():
        a27()
    if Path("results/amendment28/analysis.json").exists():
        a28()
    if Path("results/amendment29/analysis.json").exists():
        a29()
    if Path("results/amendment30/analysis.json").exists():
        a30()
