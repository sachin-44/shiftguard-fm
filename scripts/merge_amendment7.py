"""Merge the outputs that the amendment7 workflow pushed to the `amendment7-results` branch into
results/amendment7/<world>/ (world = m2ad_view, m2ad_light): runs.csv, provenance.json,
worlds.json, counts.csv, m2ad_data.sha256 and trigger.json, the declared check of how often the
combined drift trigger fired for the never-update policy, pooled and per seed (pre-change checks
on every scenario; post-change checks on the three shifted scenarios). Only aggregates are on
that branch.

  git fetch origin amendment7-results
  python scripts/merge_amendment7.py
"""

import io
import json
import subprocess
from pathlib import Path

import pandas as pd
import yaml

BRANCH = "origin/amendment7-results"
UNSHIFTED = {"ext_stable"}


def show(p: str) -> str:
    return subprocess.run(["git", "show", f"{BRANCH}:{p}"], capture_output=True, text=True, check=True).stdout


def exists(p: str) -> bool:
    return subprocess.run(["git", "cat-file", "-e", f"{BRANCH}:{p}"], capture_output=True).returncode == 0


def share(x: list) -> float | None:
    return round(sum(x) / len(x), 4) if x else None


def main() -> None:
    p = yaml.safe_load(open("params.yaml"))
    change = p["stream"]["change_at"]
    a7 = p["amendment7"]
    for world in a7["worlds"]:
        runs, prov, extra = [], {}, {}
        c = {k: [] for k in ("pre", "pre_ks", "post", "post_ks", "post_nn")}
        per_seed = {}
        for s in a7["seeds"]:
            d, name = f"runs/{world}/{s}", f"a7_{world}_{s}"
            if not exists(f"{d}/{name}_runs.csv"):
                continue
            runs.append(pd.read_csv(io.StringIO(show(f"{d}/{name}_runs.csv"))))
            prov[d] = json.loads(show(f"{d}/provenance.json"))
            for f in ("m2ad_data.sha256", "counts.csv", "worlds.json"):
                if exists(f"{d}/{f}"):
                    extra.setdefault(f, set()).add(show(f"{d}/{f}"))
            seed_pre, seed_post = [], []
            for key, log in json.loads(show(f"{d}/{name}_traces.json")).items():
                _, sc, pol = key.split("|")
                if pol != "static":
                    continue
                for b in log:
                    if b["t"] < change:
                        c["pre"].append(bool(b["input_drift"]))
                        c["pre_ks"].append(bool(b["ks_drift"]))
                        seed_pre.append(bool(b["input_drift"]))
                    elif sc not in UNSHIFTED:
                        c["post"].append(bool(b["input_drift"]))
                        c["post_ks"].append(bool(b["ks_drift"]))
                        c["post_nn"].append(bool(b["nn_drift"]))
                        seed_post.append(bool(b["input_drift"]))
            per_seed[str(s)] = {
                "pre_change_flagged_share": share(seed_pre),
                "post_change_flagged_share": share(seed_post),
            }
        if not runs:
            continue
        out = Path("results/amendment7") / world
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
            "per_seed": per_seed,
        }
        (out / "trigger.json").write_text(json.dumps(trig, indent=1) + "\n")
        print(world, len(runs), "jobs", {k: v for k, v in trig.items() if k != "per_seed"})


if __name__ == "__main__":
    main()
