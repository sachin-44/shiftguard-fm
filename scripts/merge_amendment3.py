"""Merge the per-job outputs that the amendment3 workflow pushed to the `amendment3-results`
branch into results/amendment3/<part>/ (part = dinov2_vits14, clip_vitb16, siglip_vitb16 or external), and copy
the SigLIP tuning result to results/tuning_siglip/.

  git fetch origin amendment3-results
  python scripts/merge_amendment3.py

Files are read with `git show` and concatenated unchanged; provenance of every job is kept, and
the script stops if two jobs saw different Amendment 3 split files. Needs pandas only.
"""

import io
import json
import subprocess
from pathlib import Path

import pandas as pd
import yaml

BRANCH = "origin/amendment3-results"


def show(p: str) -> str:
    return subprocess.run(["git", "show", f"{BRANCH}:{p}"], capture_output=True, text=True, check=True).stdout


def exists(p: str) -> bool:
    return subprocess.run(["git", "cat-file", "-e", f"{BRANCH}:{p}"], capture_output=True).returncode == 0


def main() -> None:
    p = yaml.safe_load(open("params.yaml"))
    a3 = p["amendment3"]
    split_hashes = set()
    jobs = {b: [(f"confirm/{b}-{s}", f"a3_{b}-{s}") for s in a3["seeds"]] for b in a3["backbones"]}
    jobs["external"] = [(f"external/{s}", f"a3ext_{s}") for s in a3["external_seeds"]]
    for part, items in jobs.items():
        runs, prov = [], {}
        for d, name in items:
            if not exists(f"{d}/{name}_runs.csv"):
                continue
            runs.append(pd.read_csv(io.StringIO(show(f"{d}/{name}_runs.csv"))))
            prov[d] = json.loads(show(f"{d}/provenance.json"))
            prov[d]["backbone"] = show(f"{d}/backbone.txt").strip()
            split_hashes.add(show(f"{d}/splits_amendment3.sha256").split()[0])
        if not runs:
            print(f"{part}: no runs yet")
            continue
        out = Path("results/amendment3") / part
        out.mkdir(parents=True, exist_ok=True)
        df = pd.concat(runs, ignore_index=True)
        df.to_csv(out / "runs.csv", index=False)
        (out / "provenance.json").write_text(json.dumps(prov, indent=1))
        print(f"{part}: {len(df)} rows from {len(runs)} jobs -> {out}")
    if exists("siglip_tune/main/selected.json"):
        t = Path("results/tuning_siglip")
        t.mkdir(parents=True, exist_ok=True)
        for f in ("selected.json", "grid.csv", "policy_check.csv", "provenance.json"):
            if exists(f"siglip_tune/main/{f}"):
                (t / f).write_text(show(f"siglip_tune/main/{f}"))
    feats = {}
    for v in p["shifts"]["variants"]:
        if exists(f"siglip_features/{v}/siglip_provenance.json"):
            feats[v] = {
                **json.loads(show(f"siglip_features/{v}/siglip_provenance.json")),
                "job": json.loads(show(f"siglip_features/{v}/provenance.json")),
            }
    if feats:
        Path("results/amendment3").mkdir(parents=True, exist_ok=True)
        Path("results/amendment3/siglip_features_provenance.json").write_text(json.dumps(feats, indent=1))
    assert len(split_hashes) <= 1, f"jobs saw different Amendment 3 splits: {split_hashes}"
    if split_hashes:
        Path("results/amendment3/splits_amendment3.sha256").write_text(split_hashes.pop() + "\n")


if __name__ == "__main__":
    main()
