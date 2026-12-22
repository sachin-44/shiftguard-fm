"""KolektorSDD2 (Amendment 4, docs/AMENDMENT_4.md): a second image source, photographed on a
real production line, for the same replay protocol.

Source: ViCoS, University of Ljubljana (Bozic, Tabernik, Skocaj, 2021), licence CC BY-NC-SA 4.0
(research, non-commercial). The images are not redistributed by this repository: the archive is
downloaded from the official link in params.yaml and its SHA-256 is recorded with every job.

The official train and test folders are pooled and re-split per seed exactly like VisA (same
fractions, stratified by label, near-duplicate groups kept whole, same leakage audit). An image is
defective when its ground-truth mask has any non-zero pixel. Images (about 230 x 630) are resized
to the same square size as VisA.

  SHIFTGUARD_DATASET=ksdd2 python -m shiftguard.ksdd2      # writes data/ksdd2/
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .config import load_params, path
from .data import duplicate_groups, leakage_audit, make_splits, near_duplicates


def fetch(url: str, raw: Path) -> tuple[Path, str]:
    raw.mkdir(parents=True, exist_ok=True)
    z = raw / "KolektorSDD2.zip"
    if not z.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "shiftguard-fm-research"})
        with urllib.request.urlopen(req, timeout=600) as r, open(z, "wb") as f:  # noqa: S310 (official link)
            while chunk := r.read(1 << 20):
                f.write(chunk)
    sha = hashlib.sha256(z.read_bytes()).hexdigest()
    out = raw / "extracted"
    if not out.exists():
        with zipfile.ZipFile(z) as zf:
            zf.extractall(out)
    return out, sha


def build(root: Path, size: int) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Read every image that has its *_GT.png mask.

    The official archive also holds a few stray "<name> (copy).png" files with no mask of
    their own; they are skipped and listed in the leakage audit (declared in Amendment 4).
    Any other image without a mask is an error.
    """
    all_imgs = sorted(f for f in root.rglob("*.png") if not f.stem.endswith("_GT"))
    skipped = [str(f.relative_to(root)) for f in all_imgs if " (copy)" in f.stem]
    imgs = [f for f in all_imgs if " (copy)" not in f.stem]
    rows, arr = [], []
    for f in imgs:
        gt = f.with_name(f.stem + "_GT.png")
        if not gt.exists():
            raise FileNotFoundError(f"no mask for {f}")
        label = int(np.asarray(Image.open(gt).convert("L")).max() > 0)
        data = f.read_bytes()
        rows.append(
            {
                "id": f"ksdd2/{f.parent.name}/{f.stem}",
                "category": "ksdd2",
                "label": label,
                "file": str(f.relative_to(root)),
                "official_split": f.parent.name,
                "sha1": hashlib.sha1(data).hexdigest(),  # noqa: S324 (fingerprint only)
            }
        )
        arr.append(np.asarray(Image.open(f).convert("RGB").resize((size, size), Image.BICUBIC), dtype=np.uint8))
    return pd.DataFrame(rows), np.stack(arr), skipped


def main() -> None:
    p = load_params()
    k = p["ksdd2"]
    root, sha = fetch(k["url"], path(k["raw_dir"], "x").parent)
    man, images, skipped = build(root, p["data"]["image_size"])
    pairs, _ = near_duplicates(images, max_mae=2.0)
    groups = duplicate_groups(len(man), pairs)
    # Amendments 6, 8, 9 and 10 add fresh seeds (columns; each seed's column is drawn independently)
    seeds = (
        k["seeds"]
        + k.get("amendment6_seeds", [])
        + p.get("amendment8", {}).get("seeds", [])
        + p.get("amendment9", {}).get("seeds", [])
        + p.get("amendment10", {}).get("seeds", [])
        + p.get("amendment12", {}).get("tuning_seeds", [])
        + p.get("amendment12", {}).get("seeds", [])
        + p.get("amendment13", {}).get("fit_seeds", [])
        + p.get("amendment13", {}).get("seeds", [])
        + p.get("amendment14", {}).get("seeds", [])
        + p.get("amendment15", {}).get("seeds", [])
        + p.get("amendment24", {}).get("seeds", [])
    )
    splits = make_splits(man, p["data"]["fractions"], seeds, groups)
    proc = path(k["processed_dir"], "x").parent
    np.save(proc / "images.npy", images)
    man.to_csv(proc / "manifest.csv", index=False)
    splits.to_csv(proc / "splits.csv", index=False)
    pd.DataFrame({"id": man["id"], "group": groups}).to_csv(proc / "groups.csv", index=False)
    audit = leakage_audit(man, splits, images)
    sizes = np.bincount(np.unique(groups, return_inverse=True)[1])
    audit["largest_near_duplicate_group"] = int(sizes.max())
    audit["archive_sha256"] = sha
    audit["n_defective"] = int(man.label.sum())
    audit["skipped_copy_files"] = skipped
    path("results", "leakage_audit_ksdd2.json").write_text(json.dumps(audit, indent=2, default=str))
    print(
        f"KSDD2: {len(man)} images, {int(man.label.sum())} defective, largest near-duplicate group "
        f"{sizes.max()}, audit passed={audit['passed']}, archive sha256 {sha}"
    )


if __name__ == "__main__":
    main()
