"""Write the Amendment 3 and 4 LaTeX tables of the ICLR-format paper from the committed analyses.

Reads results/amendment3/analysis.json and results/amendment4/analysis.json; copies numbers only.
Run from the repository root:  python docs/paper/iclr/make_tables.py
"""

import json
from pathlib import Path

OUT = Path("docs/paper/iclr")
A3 = json.loads(Path("results/amendment3/analysis.json").read_text())
A4 = json.loads(Path("results/amendment4/analysis.json").read_text())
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
    cols = [(PART[p], A3[p]["totals_mean"]) for p in parts] + [("DINOv2, KSDD2", A4["totals_mean"])]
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


if __name__ == "__main__":
    tests()
    totals()
    print("wrote tab_tests_a34.tex, tab_totals_a34.tex")
