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
