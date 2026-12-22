"""Stage `prepare`: download VisA, keep the configured categories, build the manifest,
seeded stratified splits and a leakage audit.

Outputs (all DVC-tracked):
  data/processed/images.npy      uint8 [N, S, S, 3] resized images
  data/processed/manifest.csv    one row per image (id, category, label, file, sha1)
  data/processed/splits.csv      split assignment per seed (columns seed_0, seed_1, ...)
  data/processed/groups.csv      near-duplicate group of each image
  results/leakage_audit.json     duplicate / near-duplicate checks across splits
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .config import load_params, path

SPLITS = ("train", "val", "test", "stream")


def download(url: str, raw_dir: Path) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    tar_path = raw_dir / Path(url).name
    if not tar_path.exists():
        print(f"downloading {url} -> {tar_path}")
        urllib.request.urlretrieve(url, tar_path)  # noqa: S310 (official AWS open-data URL from params)
    return tar_path


def extract(tar_path: Path, raw_dir: Path, categories: list[str]) -> None:
    todo = [c for c in categories if not (raw_dir / c / "image_anno.csv").exists()]
    if not todo:
        return
    with tarfile.open(tar_path) as tf:
        members = [m for m in tf.getmembers() if m.name.split("/")[0] in todo and m.isfile()]
        tf.extractall(raw_dir, members=members, filter="data")


def build_manifest(raw_dir: Path, categories: list[str], size: int) -> tuple[pd.DataFrame, np.ndarray]:
    rows, images = [], []
    for cat in categories:
        for label_name, label in (("Normal", 0), ("Anomaly", 1)):
            files = sorted((raw_dir / cat / "Data" / "Images" / label_name).glob("*.JPG"))
            for f in files:
                data = f.read_bytes()
                img = Image.open(f).convert("RGB").resize((size, size), Image.BICUBIC)
                rows.append(
                    {
                        "id": f"{cat}/{label_name}/{f.stem}",
                        "category": cat,
                        "label": label,
                        "file": str(f.relative_to(raw_dir)),
                        "sha1": hashlib.sha1(data).hexdigest(),  # noqa: S324 (fingerprint only)
                    }
                )
                images.append(np.asarray(img, dtype=np.uint8))
    return pd.DataFrame(rows), np.stack(images)


def duplicate_groups(n: int, pairs: list[tuple[int, int]]) -> np.ndarray:
    """Union-find: images linked by a near-duplicate pair share one group id."""
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in pairs:
        parent[find(a)] = find(b)
    return np.array([find(i) for i in range(n)])


def make_splits(
    manifest: pd.DataFrame,
    fractions: dict[str, float],
    seeds: list[int],
    groups: np.ndarray | None = None,
    names: tuple[str, ...] = SPLITS,
) -> pd.DataFrame:
    """Stratified by (category, label); near-duplicate groups always land in one split.

    A group is placed as a whole in the stratum of (its category, its highest label), so a group
    that mixes a normal and a defective image is never split across train and test.
    """
    groups = np.arange(len(manifest)) if groups is None else groups
    out = pd.DataFrame({"id": manifest["id"]})
    g_label = pd.Series(manifest["label"].to_numpy()).groupby(groups).transform("max").to_numpy()
    strata = pd.DataFrame({"category": manifest["category"].to_numpy(), "glabel": g_label})
    for seed in seeds:
        rng = np.random.default_rng(seed)
        assign = np.empty(len(manifest), dtype=object)
        for _, idx in strata.groupby(["category", "glabel"]).groups.items():
            idx = np.asarray(list(idx))
            g = np.unique(groups[idx])
            g = rng.permutation(g)
            n = len(idx)
            targets = np.cumsum([fractions[s] * n for s in names])
            filled, k = 0, 0
            for gid in g:
                members = idx[groups[idx] == gid]
                while k < len(names) - 1 and filled >= round(targets[k]):
                    k += 1
                assign[members] = names[k]
                filled += len(members)
        out[f"seed_{seed}"] = assign
    return out


def thumbnails(images: np.ndarray, size: int = 32) -> np.ndarray:
    g = np.stack([np.asarray(Image.fromarray(im).convert("L").resize((size, size), Image.BILINEAR)) for im in images])
    return g.reshape(len(images), -1).astype(np.float32)


def near_duplicates(images: np.ndarray, max_mae: float) -> tuple[list, np.ndarray]:
    """Pairs whose 32x32 grey thumbnails differ by less than `max_mae` grey levels on average.

    Industrial images of one product are aligned and look alike, so a coarse perceptual hash
    flags almost everything; a near-pixel-identical test finds re-captured frames instead.
    Also returns each image's nearest-neighbour MAE for the audit report.
    """
    t = thumbnails(images)
    n = len(t)
    nn = np.full(n, np.inf, dtype=np.float32)
    pairs = []
    step = 32  # 32 x N x 1024 floats per chunk keeps peak memory under ~1 GB on CI runners
    for i in range(0, n, step):
        d = np.abs(t[i : i + step, None, :] - t[None, :, :]).mean(-1)
        for r in range(d.shape[0]):
            d[r, i + r] = np.inf
        nn[i : i + step] = d.min(1)
        rows, cols = np.nonzero(d < max_mae)
        pairs += [(i + a, b) for a, b in zip(rows, cols, strict=True) if i + a < b]
    return pairs, nn


def leakage_audit(manifest: pd.DataFrame, splits: pd.DataFrame, images: np.ndarray, max_mae: float = 2.0) -> dict:
    """Exact (sha1) and near-identical duplicates that land in different splits of the same seed."""
    report: dict = {"n_images": int(len(manifest)), "near_duplicate_rule": f"32x32 grey MAE < {max_mae}", "seeds": {}}
    sha_groups = manifest.groupby("sha1").indices
    exact_pairs = [tuple(v) for v in sha_groups.values() if len(v) > 1]
    near_pairs, nn = near_duplicates(images, max_mae)
    report["nearest_neighbour_mae_percentiles"] = {q: float(np.percentile(nn, q)) for q in (0, 1, 5, 50)}
    report["exact_duplicate_groups"] = len(exact_pairs)
    report["near_duplicate_pairs"] = len(near_pairs)
    for col in [c for c in splits.columns if c.startswith("seed_")]:
        a = splits[col].to_numpy()
        cross_exact = sum(len({a[k] for k in grp}) > 1 for grp in exact_pairs)
        cross_near = [(manifest["id"][i], manifest["id"][j], a[i], a[j]) for i, j in near_pairs if a[i] != a[j]]
        report["seeds"][col] = {
            "split_sizes": {s: int((a == s).sum()) for s in SPLITS},
            "defects_per_split": {s: int(manifest["label"][a == s].sum()) for s in SPLITS},
            "cross_split_exact_duplicates": int(cross_exact),
            "cross_split_near_duplicates": len(cross_near),
            "near_duplicate_examples": cross_near[:10],
        }
    report["passed"] = all(
        v["cross_split_exact_duplicates"] == 0 and v["cross_split_near_duplicates"] == 0
        for v in report["seeds"].values()
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()
    p = load_params()
    d = p["data"]
    raw_dir = path(d["raw_dir"], "x").parent
    if not args.skip_download:
        tar_path = download(d["url"], raw_dir)
        extract(tar_path, raw_dir, d["categories"])
    manifest, images = build_manifest(raw_dir, d["categories"], d["image_size"])
    pairs, _ = near_duplicates(images, max_mae=2.0)
    groups = duplicate_groups(len(manifest), pairs)
    all_seeds = list(dict.fromkeys(p["v1_seeds"] + p["seeds"] + p["tuning"]["seeds"] + p["check"]["seeds"]))
    splits = make_splits(manifest, d["fractions"], all_seeds, groups)
    proc = path(d["processed_dir"], "x").parent
    np.save(proc / "images.npy", images)
    manifest.to_csv(proc / "manifest.csv", index=False)
    splits.to_csv(proc / "splits.csv", index=False)
    # near-duplicate group per image: the calibration / golden-gate halves of validation keep groups whole
    pd.DataFrame({"id": manifest["id"], "group": groups}).to_csv(proc / "groups.csv", index=False)
    audit = leakage_audit(manifest, splits, images)
    path("results", "leakage_audit.json").write_text(json.dumps(audit, indent=2, default=str))
    print(f"{len(manifest)} images, defects={int(manifest.label.sum())}, audit passed={audit['passed']}")
    # Amendment 2: the fresh seeds get their own split file, so splits.csv (and its pinned hash)
    # stays byte-identical; the same leakage audit is run on them
    a2 = p.get("amendment2", {}).get("seeds", [])
    if a2:
        s2 = make_splits(manifest, d["fractions"], a2, groups)
        s2.to_csv(proc / "splits_amendment2.csv", index=False)
        audit2 = leakage_audit(manifest, s2, images)
        path("results", "leakage_audit_amendment2.json").write_text(json.dumps(audit2, indent=2, default=str))
        print(f"Amendment 2 splits: seeds {a2[0]}-{a2[-1]}, audit passed={audit2['passed']}")
    # Amendment 3: the same, for its fresh seeds
    a3 = p.get("amendment3", {}).get("seeds", [])
    if a3:
        s3 = make_splits(manifest, d["fractions"], a3, groups)
        s3.to_csv(proc / "splits_amendment3.csv", index=False)
        audit3 = leakage_audit(manifest, s3, images)
        path("results", "leakage_audit_amendment3.json").write_text(json.dumps(audit3, indent=2, default=str))
        print(f"Amendment 3 splits: seeds {a3[0]}-{a3[-1]}, audit passed={audit3['passed']}")
    # Amendment 6: the same, for its fresh VisA seeds
    a6 = p.get("amendment6", {}).get("seeds", [])
    if a6:
        s6 = make_splits(manifest, d["fractions"], a6, groups)
        s6.to_csv(proc / "splits_amendment6.csv", index=False)
        audit6 = leakage_audit(manifest, s6, images)
        path("results", "leakage_audit_amendment6.json").write_text(json.dumps(audit6, indent=2, default=str))
        print(f"Amendment 6 splits: seeds {a6[0]}-{a6[-1]}, audit passed={audit6['passed']}")
    # Amendment 8: the same, for its fresh VisA seeds
    a8 = p.get("amendment8", {}).get("seeds", [])
    if a8:
        s8 = make_splits(manifest, d["fractions"], a8, groups)
        s8.to_csv(proc / "splits_amendment8.csv", index=False)
        audit8 = leakage_audit(manifest, s8, images)
        path("results", "leakage_audit_amendment8.json").write_text(json.dumps(audit8, indent=2, default=str))
        print(f"Amendment 8 splits: seeds {a8[0]}-{a8[-1]}, audit passed={audit8['passed']}")
    # Amendment 9: the same, for its fresh VisA seeds
    a9 = p.get("amendment9", {}).get("seeds", [])
    if a9:
        s9 = make_splits(manifest, d["fractions"], a9, groups)
        s9.to_csv(proc / "splits_amendment9.csv", index=False)
        audit9 = leakage_audit(manifest, s9, images)
        path("results", "leakage_audit_amendment9.json").write_text(json.dumps(audit9, indent=2, default=str))
        print(f"Amendment 9 splits: seeds {a9[0]}-{a9[-1]}, audit passed={audit9['passed']}")
    # Amendment 10: the same, for its fresh VisA seeds
    a10 = p.get("amendment10", {}).get("seeds", [])
    if a10:
        s10 = make_splits(manifest, d["fractions"], a10, groups)
        s10.to_csv(proc / "splits_amendment10.csv", index=False)
        audit10 = leakage_audit(manifest, s10, images)
        path("results", "leakage_audit_amendment10.json").write_text(json.dumps(audit10, indent=2, default=str))
        print(f"Amendment 10 splits: seeds {a10[0]}-{a10[-1]}, audit passed={audit10['passed']}")
    # Amendment 12: the same, for its fresh VisA seeds
    a12 = p.get("amendment12", {}).get("seeds", [])
    if a12:
        s12 = make_splits(manifest, d["fractions"], a12, groups)
        s12.to_csv(proc / "splits_amendment12.csv", index=False)
        audit12 = leakage_audit(manifest, s12, images)
        path("results", "leakage_audit_amendment12.json").write_text(json.dumps(audit12, indent=2, default=str))
        print(f"Amendment 12 splits: seeds {a12[0]}-{a12[-1]}, audit passed={audit12['passed']}")
    # Amendment 13: the same, for its fitting seeds and its fresh VisA seeds (one file)
    a13 = p.get("amendment13", {}).get("fit_seeds", []) + p.get("amendment13", {}).get("seeds", [])
    if a13:
        s13 = make_splits(manifest, d["fractions"], a13, groups)
        s13.to_csv(proc / "splits_amendment13.csv", index=False)
        audit13 = leakage_audit(manifest, s13, images)
        path("results", "leakage_audit_amendment13.json").write_text(json.dumps(audit13, indent=2, default=str))
        print(f"Amendment 13 splits: seeds {a13[0]}-{a13[-1]}, audit passed={audit13['passed']}")
    # Amendment 14: the same, for its fresh VisA seeds (its fitting seeds are Amendment 13's)
    a14 = p.get("amendment14", {}).get("seeds", [])
    if a14:
        s14 = make_splits(manifest, d["fractions"], a14, groups)
        s14.to_csv(proc / "splits_amendment14.csv", index=False)
        audit14 = leakage_audit(manifest, s14, images)
        path("results", "leakage_audit_amendment14.json").write_text(json.dumps(audit14, indent=2, default=str))
        print(f"Amendment 14 splits: seeds {a14[0]}-{a14[-1]}, audit passed={audit14['passed']}")
    # Amendment 15: the same, for its fresh VisA seeds (its fitting seeds are earlier amendments')
    a15 = p.get("amendment15", {}).get("seeds", [])
    if a15:
        s15 = make_splits(manifest, d["fractions"], a15, groups)
        s15.to_csv(proc / "splits_amendment15.csv", index=False)
        audit15 = leakage_audit(manifest, s15, images)
        path("results", "leakage_audit_amendment15.json").write_text(json.dumps(audit15, indent=2, default=str))
        print(f"Amendment 15 splits: seeds {a15[0]}-{a15[-1]}, audit passed={audit15['passed']}")
    # Amendment 16: the same, for its fresh VisA seeds (adaptation comparison)
    a16 = p.get("amendment16", {}).get("seeds", [])
    if a16:
        s16 = make_splits(manifest, d["fractions"], a16, groups)
        s16.to_csv(proc / "splits_amendment16.csv", index=False)
        audit16 = leakage_audit(manifest, s16, images)
        path("results", "leakage_audit_amendment16.json").write_text(json.dumps(audit16, indent=2, default=str))
        print(f"Amendment 16 splits: seeds {a16[0]}-{a16[-1]}, audit passed={audit16['passed']}")
    # Amendment 17: the same, for its fresh VisA seeds (tuned fine-tuning baselines)
    a17 = p.get("amendment17", {}).get("seeds", [])
    if a17:
        s17 = make_splits(manifest, d["fractions"], a17, groups)
        s17.to_csv(proc / "splits_amendment17.csv", index=False)
        audit17 = leakage_audit(manifest, s17, images)
        path("results", "leakage_audit_amendment17.json").write_text(json.dumps(audit17, indent=2, default=str))
        print(f"Amendment 17 splits: seeds {a17[0]}-{a17[-1]}, audit passed={audit17['passed']}")
    # Amendment 18: the same, for its fresh VisA seeds (label-free adaptation)
    a18 = p.get("amendment18", {}).get("seeds", [])
    if a18:
        s18 = make_splits(manifest, d["fractions"], a18, groups)
        s18.to_csv(proc / "splits_amendment18.csv", index=False)
        audit18 = leakage_audit(manifest, s18, images)
        path("results", "leakage_audit_amendment18.json").write_text(json.dumps(audit18, indent=2, default=str))
        print(f"Amendment 18 splits: seeds {a18[0]}-{a18[-1]}, audit passed={audit18['passed']}")
    # Amendment 19: the same, for its fresh VisA seeds (risk-tiered gate)
    a19 = p.get("amendment19", {}).get("seeds", [])
    if a19:
        s19 = make_splits(manifest, d["fractions"], a19, groups)
        s19.to_csv(proc / "splits_amendment19.csv", index=False)
        audit19 = leakage_audit(manifest, s19, images)
        path("results", "leakage_audit_amendment19.json").write_text(json.dumps(audit19, indent=2, default=str))
        print(f"Amendment 19 splits: seeds {a19[0]}-{a19[-1]}, audit passed={audit19['passed']}")
    # Amendment 20: the same, for its fresh VisA seeds (three-tier gate)
    a20 = p.get("amendment20", {}).get("seeds", [])
    if a20:
        s20 = make_splits(manifest, d["fractions"], a20, groups)
        s20.to_csv(proc / "splits_amendment20.csv", index=False)
        audit20 = leakage_audit(manifest, s20, images)
        path("results", "leakage_audit_amendment20.json").write_text(json.dumps(audit20, indent=2, default=str))
        print(f"Amendment 20 splits: seeds {a20[0]}-{a20[-1]}, audit passed={audit20['passed']}")
    # Amendment 21: the same, for its fresh VisA seeds (calibrated label-noise check)
    a21 = p.get("amendment21", {}).get("seeds", [])
    if a21:
        s21 = make_splits(manifest, d["fractions"], a21, groups)
        s21.to_csv(proc / "splits_amendment21.csv", index=False)
        audit21 = leakage_audit(manifest, s21, images)
        path("results", "leakage_audit_amendment21.json").write_text(json.dumps(audit21, indent=2, default=str))
        print(f"Amendment 21 splits: seeds {a21[0]}-{a21[-1]}, audit passed={audit21['passed']}")
    # Amendment 22: the same, for its fresh VisA seeds (unified gate)
    a22 = p.get("amendment22", {}).get("seeds", [])
    if a22:
        s22 = make_splits(manifest, d["fractions"], a22, groups)
        s22.to_csv(proc / "splits_amendment22.csv", index=False)
        audit22 = leakage_audit(manifest, s22, images)
        path("results", "leakage_audit_amendment22.json").write_text(json.dumps(audit22, indent=2, default=str))
        print(f"Amendment 22 splits: seeds {a22[0]}-{a22[-1]}, audit passed={audit22['passed']}")
    # Amendment 23: the same, for its fresh VisA seeds (certified gate)
    a23 = p.get("amendment23", {}).get("seeds", [])
    if a23:
        s23 = make_splits(manifest, d["fractions"], a23, groups)
        s23.to_csv(proc / "splits_amendment23.csv", index=False)
        audit23 = leakage_audit(manifest, s23, images)
        path("results", "leakage_audit_amendment23.json").write_text(json.dumps(audit23, indent=2, default=str))
        print(f"Amendment 23 splits: seeds {a23[0]}-{a23[-1]}, audit passed={audit23['passed']}")
    # Amendment 24: the same, for its fresh VisA seeds (certified gate in the streaming controller)
    a24 = p.get("amendment24", {}).get("seeds", [])
    if a24:
        s24 = make_splits(manifest, d["fractions"], a24, groups)
        s24.to_csv(proc / "splits_amendment24.csv", index=False)
        audit24 = leakage_audit(manifest, s24, images)
        path("results", "leakage_audit_amendment24.json").write_text(json.dumps(audit24, indent=2, default=str))
        print(f"Amendment 24 splits: seeds {a24[0]}-{a24[-1]}, audit passed={audit24['passed']}")
    # Amendment 25: the same, for its fresh VisA seeds (certified gate at nominal alpha 0.025)
    a25 = p.get("amendment25", {}).get("seeds", [])
    if a25:
        s25 = make_splits(manifest, d["fractions"], a25, groups)
        s25.to_csv(proc / "splits_amendment25.csv", index=False)
        audit25 = leakage_audit(manifest, s25, images)
        path("results", "leakage_audit_amendment25.json").write_text(json.dumps(audit25, indent=2, default=str))
        print(f"Amendment 25 splits: seeds {a25[0]}-{a25[-1]}, audit passed={audit25['passed']}")


if __name__ == "__main__":
    main()
