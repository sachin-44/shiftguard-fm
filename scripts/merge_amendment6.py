"""Merge the outputs that the amendment6 workflow pushed to the `amendment6-results` branch into
results/amendment6/<data>/ (data = realiad, visa, mvtec2, ksdd2): runs.csv, provenance.json and
trigger.json, the declared descriptive check of how often the combined drift trigger fired for
the never-update policy (pre-change checks on every scenario; post-change checks on the shifted
scenarios). Only aggregates are on that branch.

  git fetch origin amendment6-results
  python scripts/merge_amendment6.py
"""

import io
import json
import subprocess
from pathlib import Path

import pandas as pd
import yaml

BRANCH = "origin/amendment6-results"
UNSHIFTED = {"stable", "ext_stable"}  # scenarios with no change at all
BENIGN_OR_LABEL_ONLY = {"lighting", "prevalence"}  # VisA scenarios without a harmful input change


def show(p: str) -> str:
    return subprocess.run(["git", "show", f"{BRANCH}:{p}"], capture_output=True, text=True, check=True).stdout


def exists(p: str) -> bool:
    return subprocess.run(["git", "cat-file", "-e", f"{BRANCH}:{p}"], capture_output=True).returncode == 0


def share(x: list) -> float | None:
    return round(sum(x) / len(x), 4) if x else None


def main() -> None:
    p = yaml.safe_load(open("params.yaml"))
    change = p["stream"]["change_at"]
    for data in ("realiad", "visa", "mvtec2", "ksdd2"):
        runs, prov, extra = [], {}, {}
        c = {k: [] for k in ("pre", "pre_ks", "post", "post_ks", "post_nn")}
        for s in p["amendment6"]["seeds"]:
            d, name = f"{data}/{s}", f"a6_{data}_{s}"
            if not exists(f"{d}/{name}_runs.csv"):
                continue
            runs.append(pd.read_csv(io.StringIO(show(f"{d}/{name}_runs.csv"))))
            prov[d] = json.loads(show(f"{d}/provenance.json"))
            for f in (
                "realiad_data.sha256",
                "counts.csv",
                "splits_amendment6.sha256",
                "ksdd2_data.sha256",
                "leakage_audit_amendment6.json",
            ):
                if exists(f"{d}/{f}"):
                    extra.setdefault(f, set()).add(show(f"{d}/{f}"))
            for key, log in json.loads(show(f"{d}/{name}_traces.json")).items():
                _, sc, pol = key.split("|")
                if pol != "static":
                    continue
                for b in log:
                    if b["t"] < change:
                        c["pre"].append(bool(b["input_drift"]))
                        c["pre_ks"].append(bool(b["ks_drift"]))
                    elif sc not in UNSHIFTED and sc not in BENIGN_OR_LABEL_ONLY:
                        c["post"].append(bool(b["input_drift"]))
                        c["post_ks"].append(bool(b["ks_drift"]))
                        c["post_nn"].append(bool(b["nn_drift"]))
        if not runs:
            continue
        out = Path("results/amendment6") / data
        out.mkdir(parents=True, exist_ok=True)
        df = pd.concat(runs, ignore_index=True).drop_duplicates(["seed", "scenario", "policy"])
        df.to_csv(out / "runs.csv", index=False)
        (out / "provenance.json").write_text(json.dumps(prov, indent=1))
        for f, vals in extra.items():
            assert len(vals) == 1, f"jobs saw different {f}"
            (out / f).write_text(vals.pop())
        trig = {
            "what": "never-update policy; share of drift checks flagged by the combined trigger (K-S OR nearest "
            "neighbour), by the K-S rule alone and by the nearest-neighbour test alone",
            "pre_change_checks": len(c["pre"]),
            "pre_change_flagged_share": share(c["pre"]),
            "pre_change_flagged_share_ks": share(c["pre_ks"]),
            "post_change_checks_shifted_scenarios": len(c["post"]),
            "post_change_flagged_share": share(c["post"]),
            "post_change_flagged_share_ks": share(c["post_ks"]),
            "post_change_flagged_share_nn": share(c["post_nn"]),
        }
        (out / "trigger.json").write_text(json.dumps(trig, indent=1) + "\n")
        print(data, len(runs), "jobs", trig)


if __name__ == "__main__":
    main()
