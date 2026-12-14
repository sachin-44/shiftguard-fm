"""Fetch the frozen foundation-model features published by the extract-features workflow.

`dvc repro` cannot download DINOv2 and embed 4,709 images x 6 shift variants on a laptop
CPU in reasonable time, so the extract-features GitHub Actions workflow (or the Colab
notebook) does it once and publishes data/features/<backbone>.npz on the `features`
branch of this repository. This stage copies those files with git and checks that they
were extracted from exactly the same image manifest as data/processed/manifest.csv.
It fails loudly if anything is missing or does not match; nothing falls back silently.

  python -m shiftguard.fetch_features            # dinov2_vits14 and resnet18
  python -m shiftguard.fetch_features --ref origin/features --backbones dinov2_vits14
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys

from .config import load_params, path

BACKBONES = ("dinov2_vits14", "resnet18")


def _git_show(ref: str, name: str) -> bytes:
    out = subprocess.run(["git", "show", f"{ref}:{name}"], capture_output=True, check=False)
    if out.returncode != 0:
        raise SystemExit(
            f"Could not read {name} from {ref}: {out.stderr.decode().strip()}\n"
            "Run `git fetch origin features` first (the branch is written by the extract-features "
            "workflow), or extract the features with notebooks/colab_extract_features.ipynb."
        )
    return out.stdout


def sha1(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


def fetch(ref: str, backbones: list[str]) -> None:
    p = load_params()
    local = path(p["data"]["processed_dir"], "manifest.csv").read_bytes()
    published = _git_show(ref, "manifest.csv")
    if sha1(published) != sha1(local):
        raise SystemExit(
            "The published features were extracted from a different image manifest than "
            "data/processed/manifest.csv. Re-run the extract-features workflow."
        )
    for b in backbones:
        data = _git_show(ref, f"{b}.npz")
        out = path(p["features"]["dir"], f"{b}.npz")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
        print(f"{b}: {len(data) / 1e6:.1f} MB from {ref}, manifest sha1 {sha1(local)[:12]} matches")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="origin/features")
    ap.add_argument("--backbones", nargs="+", default=list(BACKBONES))
    a = ap.parse_args()
    subprocess.run(["git", "fetch", "-q", "origin", "features"], check=False)
    fetch(a.ref, a.backbones)


if __name__ == "__main__":
    sys.exit(main())
