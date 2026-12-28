"""CaMiT (Hugging Face `fredericlin/CaMiT-embeddings`, CC BY-NC-SA 4.0, non-commercial research; not
gated): photos of 190 car models by year, 2007-2023, with embeddings precomputed by the dataset's
authors. Only their DINOv2 ViT-S features are used (`embeddings/dinov2_s/features_{train,test}_YEAR.pt`,
each a dictionary of "features" [N, D] and "labels" [N]); no image is downloaded.

    python -m shiftguard.camit convert --src /tmp/camit/embeddings/dinov2_s --out data/external/camit
    python -m shiftguard.camit summary     # counts per year and class (no features)

The .pt files are read with torch.load(weights_only=True), which refuses anything but tensors and
plain containers, so no code inside a downloaded file can run.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_params, path

NAME = re.compile(r"features_(train|test)_(\d{4})\.pt$")


def convert(src: Path, out: Path) -> None:
    import torch

    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in sorted(src.glob("features_*.pt")):
        m = NAME.search(f.name)
        if m is None:
            continue
        split, year = m.group(1), int(m.group(2))
        d = torch.load(f, map_location="cpu", weights_only=True)
        X = d["features"].float().numpy().astype(np.float16)
        y = d["labels"].numpy().astype(np.int16)
        np.savez_compressed(out / f"{split}_{year}.npz", features=X, labels=y)
        rows.append({"split": split, "year": year, "n": len(y), "dim": X.shape[1], "classes": int(len(np.unique(y)))})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(out / "files.csv", index=False)


def load(d: Path | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    d = d or path(load_params()["external"]["camit"]["dir"], "x").parent
    parts, feats = [], []
    for f in sorted(d.glob("*_*.npz")):
        split, year = f.stem.split("_")
        z = np.load(f)
        parts.append(pd.DataFrame({"split": split, "year": int(year), "label": z["labels"].astype(int)}))
        feats.append(z["features"].astype(np.float32))
    return pd.concat(parts, ignore_index=True), np.concatenate(feats)


def summary() -> dict:
    man, _ = load()
    by = man.groupby(["year", "split"]).size().unstack()
    cls = man[man.split == "train"].groupby("label").size().sort_values(ascending=False)
    years_present = man[man.split == "train"].groupby("label").year.nunique()
    res = {
        "per_year": by.to_dict(),
        "classes": int(man.label.nunique()),
        "top20_train": cls.head(20).to_dict(),
        "classes_in_all_years": int((years_present == man.year.nunique()).sum()),
    }
    print(json.dumps(res, indent=1, default=int))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["convert", "summary"])
    ap.add_argument("--src", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.cmd == "convert":
        convert(a.src, a.out)
    else:
        summary()
