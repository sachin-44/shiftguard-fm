"""Merge the CSV outputs that the amendment26 workflow pushed to the `amendment26-results` branch into
results/amendment26/runs/ (or design/ for practice-seed items), with each job's provenance and data hashes.

  git fetch origin amendment26-results
  python scripts/merge_amendment26.py
"""

import json
import subprocess
from pathlib import Path

BRANCH = "origin/amendment26-results"


def show(p: str) -> str:
    return subprocess.run(["git", "show", f"{BRANCH}:{p}"], capture_output=True, text=True, check=True).stdout


def main() -> None:
    files = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", BRANCH], capture_output=True, text=True, check=True
    ).stdout.split()
    root = Path("results/amendment26")
    prov, hashes = {}, set()
    for f in files:
        part, name = f.split("/", 1)
        if name.endswith(".csv"):
            dest = root / ("design" if part.endswith("_design") else "runs")
            dest.mkdir(parents=True, exist_ok=True)
            (dest / name).write_text(show(f))
        elif name == "provenance.json":
            prov[part] = json.loads(show(f))
        elif name.endswith(".sha256"):
            hashes.add(show(f))
    root.mkdir(parents=True, exist_ok=True)
    (root / "provenance.json").write_text(json.dumps(prov, indent=1, sort_keys=True))
    (root / "data.sha256").write_text("".join(sorted(hashes)))
    print(len(prov), "jobs merged")


if __name__ == "__main__":
    main()
