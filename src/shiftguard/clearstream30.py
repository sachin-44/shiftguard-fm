"""Amendment 30 (docs/AMENDMENT_30.md): Amendments 27 to 29 repeated on a second real, time-ordered
dataset, WCS camera traps (the iWildCam source; LILA BC, CDLA-Permissive-1.0), 2008 to 2013, where new
camera sites come online over the years. Same stream code (src/shiftguard/clearstream.py) with years as
periods (src/shiftguard/wcs.py). FMoW was tried first and dropped: its download server cut every attempt.

  python -m shiftguard.clearstream30 run --classes <label> --seeds 100 --sub design
  python -m shiftguard.clearstream30                     # analyse
"""

from __future__ import annotations

import argparse

from . import clearstream as cs

AMENDMENT = "amendment30"
# Declared in docs/AMENDMENT_30.md: (condition, metric, a, b, predicted sign of a - b), per-seed means
DECLARED = (
    ("all", "cost", "cost_gate", "always_update", -1),
    ("all", "cost", "cost_gate", "drift_gate", -1),
    ("full/clean", "cost", "cost_gate", "no_update", -1),
    ("noisy", "harmful", "cost_gate", "always_update", -1),
)


def main(sub: str = "runs") -> None:
    import json

    from .config import path

    cs.main(sub, AMENDMENT, DECLARED, "family_ZD")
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
        r = path("docs", "RESULTS_AMENDMENT_30.md")
        pp = res["point_prediction"]
        text = (
            r.read_text()
            .replace("nine periods, 2005-2014 test images", "five periods after the first, 2009-2013 test photographs")
            .replace(
                "**Declared hypothesis",
                f"Point prediction (cost-aware within 1% of not updating, mean over the four conditions): {pp['cost_aware']} against {pp['no_update']}, ratio {pp['ratio']}, {'held' if pp['held'] else 'not held'}.\n\n**Declared hypothesis",
            )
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
