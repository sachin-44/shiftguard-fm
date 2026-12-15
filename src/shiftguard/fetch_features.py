"""Fetch the frozen foundation-model features published by the extract-features workflow.

`dvc repro` cannot download DINOv2 and embed 4,709 images x 9 shift variants on a laptop CPU
in reasonable time, so the extract-features GitHub Actions workflow does it once and
publishes the files twice: as an immutable GitHub release (`features.release_tag` in
params.yaml) and on the `features` branch. This stage downloads them, checks every file
against the SHA-256 checksums pinned in params.yaml (`features.sha256`), and checks that they
were extracted from exactly the same images as data/processed/manifest.csv. Anything missing
or different stops the pipeline; nothing falls back silently.

Sources, tried in this order:
  1. the release (public; no token needed. GITHUB_TOKEN or GH_TOKEN is used if set, which
     only raises GitHub's API rate limit)
  2. the `features` branch through git, if the release cannot be reached

  python -m shiftguard.fetch_features
  python -m shiftguard.fetch_features --source branch
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess

from .config import load_params, path

FILES = ("manifest.csv", "dinov2_vits14.npz", "resnet18.npz")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def from_release(repo: str, tag: str, token: str | None = None) -> dict[str, bytes]:
    import requests

    h = {"Accept": "application/vnd.github+json"}
    if token:
        h["Authorization"] = f"Bearer {token}"
    r = requests.get(f"https://api.github.com/repos/{repo}/releases/tags/{tag}", headers=h, timeout=60)
    r.raise_for_status()
    assets = {a["name"]: a["url"] for a in r.json()["assets"]}
    out = {}
    for name in FILES:
        if name not in assets:
            raise SystemExit(f"release {tag} has no asset {name}")
        # requests drops the Authorization header on the redirect to the storage host
        a = requests.get(assets[name], headers={**h, "Accept": "application/octet-stream"}, timeout=600)
        a.raise_for_status()
        out[name] = a.content
    return out


def _git_show(ref: str, name: str) -> bytes:
    r = subprocess.run(["git", "show", f"{ref}:{name}"], capture_output=True, check=False)
    if r.returncode != 0:
        raise SystemExit(
            f"Could not read {name} from {ref}: {r.stderr.decode().strip()}\n"
            "Download the release instead (`--source release`), or run the extract-features workflow."
        )
    return r.stdout


def from_branch(ref: str) -> dict[str, bytes]:
    """The branch keeps each .npz in 90 MB parts (git hosting refuses files over 100 MB)."""
    subprocess.run(["git", "fetch", "-q", "origin", "features"], check=False)
    listing = subprocess.run(["git", "ls-tree", "--name-only", ref], capture_output=True, text=True, check=False)
    names = listing.stdout.split()
    out = {}
    for name in FILES:
        parts = sorted(n for n in names if n.startswith(f"{name}.part-"))
        out[name] = b"".join(_git_show(ref, n) for n in parts) if parts else _git_show(ref, name)
    return out


def verify_and_write(files: dict[str, bytes], p: dict) -> None:
    pinned = p["features"].get("sha256") or {}
    for name, data in files.items():
        want = pinned.get(name)
        if want is None:
            raise SystemExit(f"no checksum pinned for {name} in params.yaml (features.sha256)")
        if sha256(data) != want:
            raise SystemExit(f"{name}: checksum {sha256(data)} does not match the pinned {want}")
    local = path(p["data"]["processed_dir"], "manifest.csv").read_bytes()
    if sha256(local) != sha256(files["manifest.csv"]):
        raise SystemExit(
            "The published features were extracted from a different image manifest than "
            "data/processed/manifest.csv, so their rows would not line up."
        )
    for name in FILES[1:]:
        path(p["features"]["dir"], name).write_bytes(files[name])
        print(f"{name}: {len(files[name]) / 1e6:.1f} MB, sha256 {sha256(files[name])[:16]} matches the pin")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["auto", "release", "branch"], default="auto")
    ap.add_argument("--ref", default="origin/features")
    a = ap.parse_args()
    p = load_params()
    f = p["features"]
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    files = None
    if a.source in ("auto", "release"):
        try:
            files = from_release(f["release_repo"], f["release_tag"], token)
            print(f"downloaded release {f['release_tag']} of {f['release_repo']}")
        except Exception as e:  # network or rate limit: the branch holds the same files
            if a.source == "release":
                raise
            print(f"release not reachable ({e}); reading the features branch instead")
    if files is None:
        files = from_branch(a.ref)
        print(f"read {a.ref}")
    verify_and_write(files, p)


if __name__ == "__main__":
    main()
