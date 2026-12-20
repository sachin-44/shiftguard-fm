"""Merge the outputs that the amendment15 workflow pushed to the `amendment15-results` branch.
Layout on the branch: <part>/<batches>/job_<first seed>/<seed>/runs.csv (plus provenance and data hashes
per job). Early runs of seeds already used (design) go to results/amendment15/design/<part>/runs.csv;
fresh-seed runs (early and test length) to results/amendment15/<part>/runs.csv.

  git fetch origin amendment15-results
  python scripts/merge_amendment15.py
"""

import io
import json
import subprocess
from pathlib import Path

import pandas as pd
import yaml

BRANCH = "origin/amendment15-results"
HASHES = ("splits_amendment15.sha256", "ksdd2_data.sha256", "realiad_data.sha256", "m2ad_data.sha256")


def show(p: str) -> str:
    return subprocess.run(["git", "show", f"{BRANCH}:{p}"], capture_output=True, text=True, check=True).stdout


def main() -> None:
    a = yaml.safe_load(open("params.yaml"))["amendment15"]
    files = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", BRANCH], capture_output=True, text=True, check=True
    ).stdout.split()
    pool = {s for seeds in a["fit_pool"].values() for s in seeds}
    for part in a["parts"]:
        groups: dict = {"design": ([], {}, {}), "": ([], {}, {})}
        for f in files:
            bits = f.split("/")
            if bits[0] != part or len(bits) != 5 or bits[-1] != "runs.csv":
                continue
            _, batches, job, seed, _ = bits
            seed = int(seed)
            sub = "design" if seed in pool else ("" if seed in a["seeds"] else None)
            if sub is None:
                continue
            runs, prov, extra = groups[sub]
            runs.append(pd.read_csv(io.StringIO(show(f))))
            jd = f"{part}/{batches}/{job}"
            prov[jd] = json.loads(show(f"{jd}/provenance.json"))
            for h in HASHES:
                if f"{jd}/{h}" in files:
                    extra.setdefault(h, set()).add(show(f"{jd}/{h}"))
        for sub, (runs, prov, extra) in groups.items():
            if not runs:
                continue
            out = Path("results/amendment15") / sub / part
            out.mkdir(parents=True, exist_ok=True)
            df = pd.concat(runs).drop_duplicates().sort_values(["batches", "seed", "scenario", "policy"])
            df.to_csv(out / "runs.csv", index=False)
            (out / "provenance.json").write_text(json.dumps(prov, indent=1, sort_keys=True))
            for h, v in extra.items():
                (out / h).write_text("".join(sorted(v)))
            print(sub or "test", part, len(df), "rows,", df.seed.nunique(), "seeds", sorted(df.batches.unique()))


if __name__ == "__main__":
    main()
