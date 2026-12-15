"""External dataset: MVTec AD 2, real lighting changes (Amendment 1, docs/AMENDMENT_1.md).

MVTec AD 2 (Heckler-Kram et al., IJCV 2026; CC BY-NC-SA 4.0, non-commercial use) photographs
the same objects under several REAL lighting set-ups. In `test_public` every object ("scene")
is captured once per lighting condition (`regular`, `overexposed`, `underexposed`, `shift_1`,
...), with good / bad labels. `train` and `validation` hold good images under regular light
only. `test_private*` have no public labels and are not used.

This module
  prepare   downloads the categories, keeps train/good, validation/good and test_public
            good/bad (no masks, no private sets), resizes to 224 x 224 and writes
            data/external/mvtec2/{images.npy, manifest.csv}
  features  frozen DINOv2-S/14 at the pinned revision (the same recipe as VisA):
            data/external/mvtec2/dinov2_vits14.npz (key `features`, rows aligned to manifest)

Each manifest row is one photograph. `scene` groups the photographs of one physical object
under different lighting, so a split never puts the same object in two places.

  python -m shiftguard.mvtec2 prepare
  python -m shiftguard.mvtec2 features
"""

from __future__ import annotations

import argparse
import hashlib
import io
import re
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .config import load_params, path

# the server refuses urllib's default user agent; say who is downloading
USER_AGENT = "shiftguard-fm-research/1.0 (course project; github.com/sachin-44/shiftguard-fm)"
NAME = re.compile(
    r"^(?P<cat>[^/]+)/(?P<split>train|validation|test_public)/(?P<label>good|bad)/(?P<idx>\d+)_(?P<cond>.+)\.png$"
)


def out_dir(p: dict) -> Path:
    d = path(p["external"]["mvtec2"]["dir"], "x").parent
    d.mkdir(parents=True, exist_ok=True)
    return d


def download(url: str, dest: Path) -> Path:
    if not dest.exists():
        print(f"downloading {url}")
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req) as r, open(dest, "wb") as f:  # noqa: S310 (official URL from params)
            while chunk := r.read(1 << 22):
                f.write(chunk)
    return dest


def read_category(tar_path: Path, size: int) -> tuple[list[dict], list[np.ndarray]]:
    rows, images = [], []
    with tarfile.open(tar_path) as tf:
        for m in tf:
            hit = NAME.match(m.name) if m.isfile() else None
            if not hit:
                continue
            g = hit.groupdict()
            data = tf.extractfile(m).read()
            img = Image.open(io.BytesIO(data)).convert("RGB").resize((size, size), Image.BICUBIC)
            label = int(g["label"] == "bad")
            # one physical object = one scene; test_public objects appear once per lighting condition
            scene = f"{g['cat']}/{g['split']}/{g['label']}/{g['idx']}"
            rows.append(
                {
                    "id": f"{g['cat']}/{g['split']}/{g['label']}/{g['idx']}_{g['cond']}",
                    "category": g["cat"],
                    "label": label,
                    "condition": g["cond"],
                    "source_split": g["split"],
                    "scene": scene,
                    "file": m.name,
                    "sha1": hashlib.sha1(data).hexdigest(),  # noqa: S324 (fingerprint only)
                }
            )
            images.append(np.asarray(img, dtype=np.uint8))
    return rows, images


def prepare(p: dict, keep_archives: bool = False) -> None:
    cfg = p["external"]["mvtec2"]
    d = out_dir(p)
    rows, images = [], []
    for cat in cfg["categories"]:
        tar_path = download(cfg["url"].format(category=cat), d / f"{cat}.tar.gz")
        r, im = read_category(tar_path, p["data"]["image_size"])
        print(f"{cat}: {len(r)} labelled photographs")
        rows += r
        images += im
        if not keep_archives:
            tar_path.unlink()
    order = np.argsort([r["id"] for r in rows], kind="stable")
    manifest = pd.DataFrame([rows[i] for i in order])
    np.save(d / "images.npy", np.stack([images[i] for i in order]))
    manifest.to_csv(d / "manifest.csv", index=False)
    print(manifest.groupby(["category", "label", "condition"]).size().to_string())


def features(p: dict, device: str = "cpu") -> None:
    import time

    from .features import embed, load_backbone

    d = out_dir(p)
    images = np.load(d / "images.npy")
    model = load_backbone("dinov2_vits14", device=device)
    t0 = time.perf_counter()
    X = embed(model, "dinov2_vits14", images, device)
    ms = (time.perf_counter() - t0) / len(images) * 1000
    np.savez_compressed(d / "dinov2_vits14.npz", features=X.astype(np.float32), ms_per_image=np.array([ms]))
    print(f"dinov2_vits14: {X.shape}, {ms:.1f} ms/image")


def fetch(p: dict) -> None:
    """Download the published MVTec AD 2 features (public release, no token) and check them
    against the SHA-256 pins in params.yaml (external.mvtec2.sha256)."""
    import hashlib

    import requests

    cfg = p["external"]["mvtec2"]
    d = out_dir(p)
    base = f"https://github.com/{cfg['repo']}/releases/download/{cfg['release_tag']}"
    for asset, local in (("mvtec2_manifest.csv", "manifest.csv"), ("mvtec2_dinov2_vits14.npz", "dinov2_vits14.npz")):
        r = requests.get(f"{base}/{asset}", timeout=300)
        r.raise_for_status()
        got = hashlib.sha256(r.content).hexdigest()
        if got != cfg["sha256"][asset]:
            raise SystemExit(f"{asset}: SHA-256 {got} does not match the pin {cfg['sha256'][asset]}")
        (d / local).write_bytes(r.content)
        print(f"{asset}: OK ({len(r.content) / 1e6:.1f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "features", "fetch"])
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    p = load_params()
    {"prepare": lambda: prepare(p), "features": lambda: features(p, a.device), "fetch": lambda: fetch(p)}[a.step]()


if __name__ == "__main__":
    main()
