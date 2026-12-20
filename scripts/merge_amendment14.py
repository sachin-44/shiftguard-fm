"""Merge the outputs that the amendment14 workflow pushed to the `amendment14-results` branch.
Tuning-seed runs (design) go to results/amendment14/design/<part>/runs.csv; fresh-seed runs at the test
length to results/amendment14/<part>/runs.csv, with provenance and the data hashes the jobs recorded.

  git fetch origin amendment14-results
  python scripts/merge_amendment14.py
"""

import io
import json
import subprocess
from pathlib import Path

import pandas as pd
import yaml

BRANCH = "origin/amendment14-results"
HASHES = ("splits_amendment14.sha256", "ksdd2_data.sha256", "realiad_data.sha256", "m2ad_data.sha256")


def show(p: str) -> str:
    return subprocess.run(["git", "show", f"{BRANCH}:{p}"], capture_output=True, text=True, check=True).stdout


def exists(p: str) -> bool:
    return subprocess.run(["git", "cat-file", "-e", f"{BRANCH}:{p}"], capture_output=True).returncode == 0


def main() -> None:
    a = yaml.safe_load(open("params.yaml"))["amendment14"]
    groups = {
        "design": [(s, b) for s in a["fit_seeds"] for b in [144]],
        "": [(s, a["test_length"]) for s in a["seeds"]],
    }
    for sub, items in groups.items():
        for part in a["parts"]:
            runs, prov, extra = [], {}, {}
            for s, b in items:
                d = f"{part}/{s}/{b}"
                if not exists(f"{d}/runs.csv"):
                    continue
                runs.append(pd.read_csv(io.StringIO(show(f"{d}/runs.csv"))))
                prov[d] = json.loads(show(f"{d}/provenance.json"))
                for f in HASHES:
                    if exists(f"{d}/{f}"):
                        extra.setdefault(f, set()).add(show(f"{d}/{f}"))
            if not runs:
                continue
            out = Path("results/amendment14") / sub / part
            out.mkdir(parents=True, exist_ok=True)
            df = pd.concat(runs).drop_duplicates()
            df.to_csv(out / "runs.csv", index=False)
            (out / "provenance.json").write_text(json.dumps(prov, indent=1, sort_keys=True))
            for f, v in extra.items():
                (out / f).write_text("".join(sorted(v)))
            print(sub or "test", part, len(df), "rows,", df.seed.nunique(), "seeds")


if __name__ == "__main__":
    main()
