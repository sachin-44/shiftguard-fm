"""Merge the JSON outputs that the amendment20 workflow pushed to the `amendment20-results` branch into
results/amendment20/runs/, with each job's provenance and data hashes.

  git fetch origin amendment20-results
  python scripts/merge_amendment20.py
"""

import json
import subprocess
from pathlib import Path

BRANCH = "origin/amendment20-results"


def show(p: str) -> str:
    return subprocess.run(["git", "show", f"{BRANCH}:{p}"], capture_output=True, text=True, check=True).stdout


def main() -> None:
    files = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", BRANCH], capture_output=True, text=True, check=True
    ).stdout.split()
    out = Path("results/amendment20/runs")
    out.mkdir(parents=True, exist_ok=True)
    prov, hashes = {}, set()
    for f in files:
        part, name = f.split("/", 1)
        if name.endswith(".json") and "_" in name and not name.startswith(("leakage", "provenance")):
            (out / name).write_text(show(f))
        elif name == "provenance.json":
            prov[part] = json.loads(show(f))
        elif name.endswith(".sha256"):
            hashes.add(show(f))
    Path("results/amendment20/provenance.json").write_text(json.dumps(prov, indent=1, sort_keys=True))
    Path("results/amendment20/data.sha256").write_text("".join(sorted(hashes)))
    print(len(prov), "jobs merged")


if __name__ == "__main__":
    main()
