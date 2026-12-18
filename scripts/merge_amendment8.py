"""Merge the outputs that the amendment8 workflow pushed to the `amendment8-results` branch into
results/amendment8/<part>/: runs.csv, trigger.json (per seed and the mean over seeds),
provenance.json and the data hashes the jobs recorded. Only aggregates are on that branch.

  git fetch origin amendment8-results
  python scripts/merge_amendment8.py
"""

import io
import json
import subprocess
from pathlib import Path

import pandas as pd
import yaml

BRANCH = "origin/amendment8-results"
HASHES = ("splits_amendment8.sha256", "ksdd2_data.sha256", "realiad_data.sha256", "m2ad_data.sha256")


def show(p: str) -> str:
    return subprocess.run(["git", "show", f"{BRANCH}:{p}"], capture_output=True, text=True, check=True).stdout


def exists(p: str) -> bool:
    return subprocess.run(["git", "cat-file", "-e", f"{BRANCH}:{p}"], capture_output=True).returncode == 0


def main(prefix: str = "") -> None:
    """prefix "" merges the declared runs; "sensitivity_review_0.3" the exploratory sensitivity run."""
    a8 = yaml.safe_load(open("params.yaml"))["amendment8"]
    for part in a8["parts"]:
        runs, prov, trig, extra = [], {}, {}, {}
        for s in a8["seeds"]:
            d = f"{prefix}/{part}/{s}" if prefix else f"{part}/{s}"
            if not exists(f"{d}/runs.csv"):
                continue
            runs.append(pd.read_csv(io.StringIO(show(f"{d}/runs.csv"))))
            prov[d] = json.loads(show(f"{d}/provenance.json"))
            trig[str(s)] = json.loads(show(f"{d}/trigger.json"))
            for f in HASHES:
                if exists(f"{d}/{f}"):
                    extra.setdefault(f, set()).add(show(f"{d}/{f}"))
        if not runs:
            continue
        out = Path("results/amendment8") / prefix / part
        out.mkdir(parents=True, exist_ok=True)
        df = pd.concat(runs, ignore_index=True).drop_duplicates(["seed", "scenario", "policy"])
        df.sort_values(["seed", "scenario", "policy"]).to_csv(out / "runs.csv", index=False)
        (out / "provenance.json").write_text(json.dumps(prov, indent=1))
        keys = sorted({k for v in trig.values() for k in v})
        mean = {}
        for k in keys:
            vals = [v[k] for v in trig.values() if v.get(k) is not None]
            mean[k] = round(sum(vals) / len(vals), 4) if vals else None
        (out / "trigger.json").write_text(json.dumps({"mean_over_seeds": mean, "per_seed": trig}, indent=1))
        for f, vals in extra.items():
            assert len(vals) == 1, f"jobs saw different {f}"
            (out / f).write_text(vals.pop())
        print(part, len(df), "rows,", df.seed.nunique(), "seeds")


if __name__ == "__main__":
    import sys

    main(sys.argv[1] if len(sys.argv) > 1 else "")
