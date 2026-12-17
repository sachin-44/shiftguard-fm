"""Merge the Real-IAD outputs that the amendment5 workflow pushed to the `amendment5-results`
branch into results/amendment5/realiad/. Only aggregates are on that branch (no images, file
names or features). Accepts whole-seed jobs (confirm/900) or seed-by-scenario jobs
(confirm/900_real_lighting). Stops if two jobs saw different feature files.

  git fetch origin amendment5-results
  python scripts/merge_amendment5.py
"""

import io
import json
import subprocess
from pathlib import Path

import pandas as pd
import yaml

BRANCH = "origin/amendment5-results"
SCENARIOS = ["ext_stable", "real_lighting", "real_lighting_contaminated", "real_lighting_failed_update"]


def show(p: str) -> str:
    return subprocess.run(["git", "show", f"{BRANCH}:{p}"], capture_output=True, text=True, check=True).stdout


def exists(p: str) -> bool:
    return subprocess.run(["git", "cat-file", "-e", f"{BRANCH}:{p}"], capture_output=True).returncode == 0


def main() -> None:
    p = yaml.safe_load(open("params.yaml"))
    runs, prov, data_hashes, counts = [], {}, set(), None
    drift = {"pre": [], "post": [], "post_flagged": []}  # never-update policy, shifted scenarios
    for s in p["external"]["realiad"]["seeds"]:
        jobs = [(f"confirm/{s}", f"a5_{s}")]
        if not exists(f"confirm/{s}/a5_{s}_runs.csv"):
            jobs = [(f"confirm/{s}_{sc}", f"a5_{s}_{sc}") for sc in SCENARIOS]
        for d, name in jobs:
            if not exists(f"{d}/{name}_runs.csv"):
                continue
            runs.append(pd.read_csv(io.StringIO(show(f"{d}/{name}_runs.csv"))))
            prov[d] = json.loads(show(f"{d}/provenance.json"))
            data_hashes.add(show(f"{d}/realiad_data.sha256"))
            counts = show(f"{d}/counts.csv")
            traces = json.loads(show(f"{d}/{name}_traces.json"))
            for key, log in traces.items():
                _, sc, pol = key.split("|")
                if pol != "static" or sc == "ext_stable":
                    continue
                for b in log:
                    (drift["pre"] if b["t"] < p["stream"]["change_at"] else drift["post"]).append(b["drift_share"])
                    if b["t"] >= p["stream"]["change_at"]:
                        drift["post_flagged"].append(bool(b["input_drift"]))
    assert len(data_hashes) <= 1, "jobs saw different Real-IAD features"
    out = Path("results/amendment5/realiad")
    out.mkdir(parents=True, exist_ok=True)
    if runs:
        df = pd.concat(runs, ignore_index=True).drop_duplicates(["seed", "scenario", "policy"])
        df.to_csv(out / "runs.csv", index=False)
        (out / "provenance.json").write_text(json.dumps(prov, indent=1))
        (out / "realiad_data.sha256").write_text(data_hashes.pop())
        (out / "counts.csv").write_text(counts)
        n = len(drift["post"])
        summary = {
            "what": "drift-monitor share of drifted components per batch, never-update policy, shifted scenarios",
            "threshold": p["controller"]["drift_share"],
            "pre_change_mean": round(sum(drift["pre"]) / len(drift["pre"]), 4),
            "post_change_mean": round(sum(drift["post"]) / n, 4),
            "post_change_max": round(max(drift["post"]), 4),
            "post_change_batches": n,
            "post_change_flagged_share": round(sum(drift["post_flagged"]) / n, 4),
        }
        (out / "drift_share.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"{len(runs)} jobs merged")


if __name__ == "__main__":
    main()
