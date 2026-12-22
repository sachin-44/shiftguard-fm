"""Amendment 29 (docs/AMENDMENT_29.md): on CLEAR-10 (DINOv2), buy labels only when the frozen drift test
fires AND a label-free estimate of the rise in errors (average thresholded confidence) over one period is
worth the labels' declared price; the threshold is the ratio of two declared prices, not tuned.

  python -m shiftguard.clearstream29 run --classes bus --seeds 100 --sub design
  python -m shiftguard.clearstream29                     # analyse
"""

from __future__ import annotations

import argparse

from . import clearstream as cs

AMENDMENT = "amendment29"
# Declared in docs/AMENDMENT_29.md: (condition, metric, a, b, predicted sign of a - b), per-seed means
DECLARED = (
    ("all", "cost", "cost_gate", "drift_gate", -1),
    ("all", "cost", "cost_gate", "always_update", -1),
)


def main(sub: str = "runs") -> None:
    import json

    from .config import path

    cs.main(sub, AMENDMENT, DECLARED, "family_ZC")
    f = path("results", AMENDMENT, "analysis.json" if sub == "runs" else "design.json")
    res = json.loads(f.read_text())
    if not res.get("by_condition"):
        return
    # point prediction: over the four conditions, cost-aware within 1% of not updating
    bc = res["by_condition"]
    ca = sum(v["cost_gate"]["cost"] for v in bc.values()) / len(bc)
    nu = sum(v["no_update"]["cost"] for v in bc.values()) / len(bc)
    res["point_prediction"] = {
        "predicted": "mean cost per stream within 1% of not updating",
        "cost_aware": round(ca, 2),
        "no_update": round(nu, 2),
        "ratio": round(ca / nu, 4),
        "held": bool(ca <= 1.01 * nu),
    }
    res["supported"] = bool(res["point_prediction"]["held"] and res["supported"])
    f.write_text(json.dumps(res, indent=2))
    if sub == "runs":
        r = path("docs", "RESULTS_AMENDMENT_29.md")
        pp = res["point_prediction"]
        text = r.read_text().replace(
            "**Declared hypothesis",
            f"Point prediction (cost-aware within 1% of not updating, mean over the four conditions): {pp['cost_aware']} against {pp['no_update']}, ratio {pp['ratio']}, {'held' if pp['held'] else 'not held'}.\n\n**Declared hypothesis",
        )
        ok = "supported" if res["supported"] else "not supported"
        text = text.replace("Declared hypothesis supported", f"Declared hypothesis {ok}").replace(
            "Declared hypothesis not supported", f"Declared hypothesis {ok}"
        )
        r.write_text(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="analyse")
    ap.add_argument("--classes", nargs="+")
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--sub", default="runs")
    a = ap.parse_args()
    if a.cmd == "run":
        cs.run(a.classes, a.seeds, a.sub, AMENDMENT)
    elif a.cmd == "design-analyse":
        main("design")
    else:
        main()
