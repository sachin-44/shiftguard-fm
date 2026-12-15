"""Merge the per-seed outputs that the experiments workflow pushed to the `amendment1-results`
branch into results/stream/ (stage confirm) or results/external/ (stage external).

  git fetch origin amendment1-results
  python scripts/merge_runs.py confirm 400 401 ... 409
  python scripts/merge_runs.py external 500 ... 509

Files are read with `git show` and concatenated unchanged; the summary is recomputed from the
merged runs with the same function the simulate stage uses; provenance of every job is kept.
"""

import io
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from shiftguard.simulate import summarise  # noqa: E402

BRANCH = "origin/amendment1-results"


def show(p: str) -> str:
    return subprocess.run(["git", "show", f"{BRANCH}:{p}"], capture_output=True, text=True, check=True).stdout


def main() -> None:
    stage, seeds = sys.argv[1], sys.argv[2:]
    out = Path("results") / ("stream" if stage == "confirm" else "external")
    name = "stream" if stage == "confirm" else "external"
    out.mkdir(parents=True, exist_ok=True)
    runs, traces, prov, backbone = [], {}, {}, set()
    for s in seeds:
        d = f"{stage}/{s}"
        runs.append(pd.read_csv(io.StringIO(show(f"{d}/{stage}_{s}_runs.csv"))))
        traces.update(json.loads(show(f"{d}/{stage}_{s}_traces.json")))
        prov[s] = json.loads(show(f"{d}/provenance.json"))
        backbone.add(show(f"{d}/backbone.txt").strip())
    assert len(backbone) == 1, backbone
    df = pd.concat(runs, ignore_index=True)
    df.to_csv(out / f"{name}_runs.csv", index=False)
    summarise(df).to_csv(out / f"{name}_summary.csv", index=False)
    (out / f"{name}_traces.json").write_text(json.dumps(traces))
    (out / "backbone.txt").write_text(backbone.pop() + "\n")
    (out / "provenance.json").write_text(json.dumps(prov, indent=1))
    print(f"{len(df)} rows from {len(seeds)} seeds -> {out}")


if __name__ == "__main__":
    main()
