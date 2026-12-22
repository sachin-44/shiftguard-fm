"""CLEAR-10 (Lin et al., NeurIPS 2021 Datasets and Benchmarks; CC BY 4.0): a real, time-ordered stream.

CLEAR-10 holds Flickr photographs (YFCC100M) uploaded from 2004 to 2014, sorted into 11 time buckets by
upload date, with 11 classes (10 objects and BACKGROUND) labelled by crowd workers: 300 training and 50
test images per class and bucket (buckets 1 to 10 for training, 0 to 10 for testing). The visual world
drifts over the decade (cameras, styles, products), which makes it a real long-running distribution
shift, though of everyday photographs, not an inspection line.

  python -m shiftguard.clear10 fetch                      # download the two image archives (pinned revision)
  python -m shiftguard.clear10 features --bucket 3        # frozen DINOv2 features for one bucket
  python -m shiftguard.clear10 combine                    # one manifest + one feature file for all buckets

Images are resized to 224 x 224 (bicubic), as for VisA. Only features and a manifest (bucket, class,
split, file name) are kept; images are not redistributed.
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_params, path

REPO = "elvishelvis6/CLEAR-Continual_Learning_Benchmark"
FILES = {"train": "clear10-train-image-only.zip", "test": "clear10-test.zip"}


def cfg() -> dict:
    return load_params()["clear10"]


def fetch() -> None:
    from huggingface_hub import hf_hub_download

    c = cfg()
    d = path(c["dir"], "x").parent
    for f in FILES.values():
        hf_hub_download(REPO, f, repo_type="dataset", revision=c["revision"], local_dir=d)
        print("fetched", f)


def _entries(split: str, bucket: int) -> list[tuple[str, str]]:
    c = cfg()
    z = zipfile.ZipFile(path(c["dir"], FILES[split]))
    root = "train_image_only" if split == "train" else "test"
    pre = f"{root}/labeled_images/{bucket}/"
    out = []
    for n in z.namelist():
        if n.startswith(pre) and n.lower().endswith((".jpg", ".jpeg", ".png")):
            out.append((n, n[len(pre) :].split("/")[0]))
    return sorted(out)


def features(bucket: int, backbone: str = "dinov2_vits14", size: int = 224) -> None:
    from PIL import Image

    from .features import embed, load_backbone

    c = cfg()
    model = load_backbone(backbone)
    rows, feats = [], []
    for split in ("train", "test"):
        z = zipfile.ZipFile(path(c["dir"], FILES[split]))
        ents = _entries(split, bucket)
        for i in range(0, len(ents), 256):
            chunk = ents[i : i + 256]
            imgs = np.stack(
                [
                    np.asarray(Image.open(io.BytesIO(z.read(n))).convert("RGB").resize((size, size), Image.BICUBIC))
                    for n, _ in chunk
                ]
            )
            feats.append(embed(model, backbone, imgs))
            rows += [{"bucket": bucket, "split": split, "label": lab, "file": Path(n).name} for n, lab in chunk]
        print(f"bucket {bucket} {split}: {len(ents)} images")
    out = path(c["dir"], "features", f"{backbone}_b{bucket:02d}.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, features=np.concatenate(feats).astype(np.float32))
    pd.DataFrame(rows).to_csv(out.with_suffix(".csv"), index=False)


def combine(backbone: str = "dinov2_vits14") -> None:
    c = cfg()
    d = path(c["dir"], "features", "x").parent
    man, X = [], []
    for f in sorted(d.glob(f"{backbone}_b*.npz")):
        X.append(np.load(f)["features"])
        man.append(pd.read_csv(f.with_suffix(".csv")))
    man = pd.concat(man, ignore_index=True)
    np.savez_compressed(path(c["dir"], f"{backbone}.npz"), features=np.concatenate(X))
    man.to_csv(path(c["dir"], "manifest.csv"), index=False)
    print(json.dumps(man.groupby(["split", "bucket"]).size().unstack(0).to_dict()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--bucket", type=int)
    ap.add_argument("--backbone", default="dinov2_vits14")
    a = ap.parse_args()
    {"fetch": fetch, "features": lambda: features(a.bucket, a.backbone), "combine": lambda: combine(a.backbone)}[
        a.cmd
    ]()
