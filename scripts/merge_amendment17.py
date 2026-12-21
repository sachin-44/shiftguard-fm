"""Merge the JSON outputs that the amendment17 workflow pushed to the `amendment17-results` branch
into results/amendment17/runs/ (design and test runs), with each job's provenance.

  git fetch origin amendment17-results
  python scripts/merge_amendment17.py
"""

import json
import subprocess
from pathlib import Path

BRANCH = "origin/amendment17-results"


def show(p: str) -> str:
    return subprocess.run(["git", "show", f"{BRANCH}:{p}"], capture_output=True, text=True, check=True).stdout


def main() -> None:
    files = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", BRANCH], capture_output=True, text=True, check=True
    ).stdout.split()
    out = Path("results/amendment17/runs")
    out.mkdir(parents=True, exist_ok=True)
    prov = {}
    for f in files:
        d, name = f.split("/", 1)
        if "smoke" in d or not name.endswith(".json") or name in ("provenance.json",) or name.startswith("leakage"):
            continue
        (out / name).write_text(show(f))
        prov[d] = json.loads(show(f"{d}/provenance.json"))
    Path("results/amendment17/provenance.json").write_text(json.dumps(prov, indent=1, sort_keys=True))
    print(len(prov), "jobs merged")


if __name__ == "__main__":
    main()
