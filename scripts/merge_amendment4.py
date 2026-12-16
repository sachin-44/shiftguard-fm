"""Merge the per-seed KSDD2 outputs that the amendment4 workflow pushed to the
`amendment4-results` branch into results/amendment4/ksdd2/. Stops if two jobs saw different
KSDD2 archives or split files.

  git fetch origin amendment4-results
  python scripts/merge_amendment4.py
"""

import io
import json
import subprocess
from pathlib import Path

import pandas as pd
import yaml

BRANCH = "origin/amendment4-results"


def show(p: str) -> str:
    return subprocess.run(["git", "show", f"{BRANCH}:{p}"], capture_output=True, text=True, check=True).stdout


def exists(p: str) -> bool:
    return subprocess.run(["git", "cat-file", "-e", f"{BRANCH}:{p}"], capture_output=True).returncode == 0


def main() -> None:
    p = yaml.safe_load(open("params.yaml"))
    runs, prov, data_hashes, archives = [], {}, set(), set()
    for s in p["ksdd2"]["seeds"]:
        d, name = f"confirm/{s}", f"a4_{s}"
        if not exists(f"{d}/{name}_runs.csv"):
            continue
        runs.append(pd.read_csv(io.StringIO(show(f"{d}/{name}_runs.csv"))))
        prov[d] = json.loads(show(f"{d}/provenance.json"))
        data_hashes.add(show(f"{d}/ksdd2_data.sha256"))
        audit = json.loads(show(f"{d}/leakage_audit_ksdd2.json"))
        archives.add(audit["archive_sha256"])
    assert len(data_hashes) <= 1 and len(archives) <= 1, "jobs saw different KSDD2 data"
    out = Path("results/amendment4/ksdd2")
    out.mkdir(parents=True, exist_ok=True)
    if runs:
        pd.concat(runs, ignore_index=True).to_csv(out / "runs.csv", index=False)
        (out / "provenance.json").write_text(json.dumps(prov, indent=1))
        (out / "ksdd2_data.sha256").write_text(data_hashes.pop())
        Path("results/leakage_audit_ksdd2.json").write_text(json.dumps(audit, indent=2))
    print(f"{len(runs)} seeds merged; archive {archives}")


if __name__ == "__main__":
    main()
