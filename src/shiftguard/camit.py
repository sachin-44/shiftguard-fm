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


def _pick(d, name: str):
    """The feature matrix and the label vector of one file, whatever the dictionary's keys are called:
    the only two-dimensional floating tensor and the only one-dimensional integer one of equal length."""
    import torch

    items = d.items() if isinstance(d, dict) else enumerate(d)
    desc = {str(k): (type(v).__name__, tuple(getattr(v, "shape", ())), str(getattr(v, "dtype", ""))) for k, v in items}
    feats = [v for v in (d.values() if isinstance(d, dict) else d) if torch.is_tensor(v) and v.ndim == 2]
    labs = [v for v in (d.values() if isinstance(d, dict) else d) if torch.is_tensor(v) and v.ndim == 1]
    labs = [v for v in labs if not torch.is_floating_point(v)] or labs
    if not labs and isinstance(d, dict) and isinstance(d.get("labels"), list):  # the release keeps a list
        labs = [d["labels"]]
    if len(feats) != 1 or len(labs) != 1 or len(feats[0]) != len(labs[0]):
        raise SystemExit(f"{name}: cannot tell features from labels: {desc}")
    lab = labs[0].numpy() if torch.is_tensor(labs[0]) else np.asarray(labs[0])
    print(name, desc, "label examples:", [str(v) for v in lab[:3]], flush=True)
    return feats[0].float().numpy().astype(np.float16), lab.astype(str)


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
        X, y = _pick(d, f.name)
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
        parts.append(pd.DataFrame({"split": split, "year": int(year), "label": z["labels"].astype(str)}))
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


def targets(man: pd.DataFrame, n: int = 10) -> list[int]:
    """The declared stream targets: the n car models with the most training images over all years."""
    return (
        man[man.split == "train"].groupby("label").size().sort_values(ascending=False, kind="stable").index[:n].tolist()
    )


def stream_table(n_targets: int = 10, others_train: int = 3000, others_test: int = 1000, seed: int = 5050):
    """Periods are years (2007 = 1 ... 2023 = 17). Each year keeps every image of the target models and a
    fixed random sample of the other models' images (the same for every run), so a stream is one target
    model against everything else, as CLEAR-10's streams are."""
    man, X = load()
    tg = set(targets(man, n_targets))
    rng = np.random.default_rng(seed)
    keep = []
    for (_year, split), g in man.groupby(["year", "split"]):
        own = g.index[g.label.isin(tg)].to_numpy()
        rest = g.index[~g.label.isin(tg)].to_numpy()
        k = others_train if split == "train" else others_test
        keep.append(own)
        keep.append(rng.choice(rest, min(k, len(rest)), replace=False))
    keep = np.sort(np.concatenate(keep))
    m = man.loc[keep].reset_index(drop=True)
    out = pd.DataFrame(
        {
            "label": np.where(m.label.isin(tg), "m_" + m.label.astype(str), "other"),
            "bucket": m.year - m.year.min() + 1,
            "split": m.split,
        }
    )
    return out, X[keep]
