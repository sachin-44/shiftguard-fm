"""External dataset: Real-IAD, real viewpoint changes (Amendment 5, docs/AMENDMENT_5.md).

Real-IAD (Wang et al., CVPR 2024; Hugging Face `Real-IAD/Real-IAD`, CC BY-NC-SA 4.0, research
only, gated) photographs each physical object from five fixed camera positions C1-C5. Nothing
from it is committed or published here: jobs download it with the HF_TOKEN repository secret.

  inspect   read the annotation files and ONE category archive and write
            results/realiad_inspect.json: structure only (field names, counts, file-name
            patterns with digits masked). No image is decoded beyond its size, nothing is embedded.
  features  for every category in one shard: download its 256-pixel archive, keep the images the
            official annotation lists, resize to 224 x 224, embed with frozen DINOv2-S/14, write
            data/external/realiad/shard_<k>/{manifest.csv, dinov2_vits14.npz}, delete the archive
  combine   join the shards into data/external/realiad/{manifest.csv, dinov2_vits14.npz}, the
            layout simulate.build_external_world reads
  counts    aggregate counts (category x camera x label) for publication

  python -m shiftguard.realiad inspect
  python -m shiftguard.realiad features --shard 0
  python -m shiftguard.realiad combine
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .config import load_params, path

# sample key and camera position from an image file name, e.g. <category>_0001_OK_C1_<time>.jpg
# (the pattern used by the dataset's own evaluation code)
SAMPLE = re.compile(r"([a-zA-Z][a-zA-Z0-9_]*_[0-9]{4}_[A-Z][A-Z_]*[A-Z])_(C[0-9])_")
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def cfg(p: dict) -> dict:
    return p["external"]["realiad"]


def out_dir(p: dict) -> Path:
    d = path(cfg(p)["dir"], "x").parent
    d.mkdir(parents=True, exist_ok=True)
    return d


def _token() -> str:
    tok = os.environ.get("HF_TOKEN", "")
    if not tok:
        raise SystemExit("HF_TOKEN is not set: add it as a repository Actions secret (docs/REAL_IAD_ACCESS.md)")
    return tok


def hf_file(p: dict, filename: str, dest: Path) -> Path:
    """Download one file of the gated dataset with the HF_TOKEN secret (the token is never printed)."""
    from huggingface_hub import hf_hub_download

    c = cfg(p)
    return Path(
        hf_hub_download(
            repo_id=c["repo_id"],
            repo_type="dataset",
            filename=filename,
            revision=c.get("revision"),
            token=_token(),
            local_dir=dest,
        )
    )


def _mask(s: str) -> str:
    return re.sub(r"\d", "#", s)


def _sha256(f: Path) -> str:
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        while chunk := fh.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def load_annotations(json_zip: Path, subdir: str) -> dict[str, list[dict]]:
    """Per category, the pooled train + test entries of the official annotation set `subdir`."""
    out: dict[str, list[dict]] = {}
    with zipfile.ZipFile(json_zip) as z:
        for name in sorted(z.namelist()):
            parts = name.strip("/").split("/")
            if not name.endswith(".json") or len(parts) < 2 or parts[-2] != subdir:
                continue
            d = json.loads(z.read(name))
            entries = []
            for key in ("train", "test"):
                for e in d.get(key, []):
                    entries.append({**e, "_list": key})
            out[parts[-1][: -len(".json")]] = entries
    return out


def inspect(p: dict) -> None:
    c = cfg(p)
    tmp = Path("/tmp/realiad_inspect")
    tmp.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import list_repo_files

    files = list_repo_files(c["repo_id"], repo_type="dataset", revision=c.get("revision"), token=_token())
    res_zips = sorted(f for f in files if f.startswith(c["resolution"] + "/") and f.endswith(".zip"))
    rep: dict = {
        "repo_id": c["repo_id"],
        "n_repo_files": len(files),
        "top_level": sorted({f.split("/")[0] for f in files}),
        "resolution_archives": [Path(f).stem for f in res_zips],
    }
    jz = hf_file(p, c["annotations"], tmp)
    rep["annotations_sha256"] = _sha256(jz)
    with zipfile.ZipFile(jz) as z:
        names = z.namelist()
        rep["annotation_dirs"] = dict(Counter(n.strip("/").rsplit("/", 1)[0] for n in names if n.endswith(".json")))
        js = sorted(n for n in names if n.endswith(".json"))
        # the declared annotation set if present, otherwise the first file (recorded either way)
        first = next((n for n in js if f"/{c['annotation_set']}/" in f"/{n}"), js[0])
        d = json.loads(z.read(first))
    rep["json_top_keys"] = sorted(d)
    rep["json_meta"] = {k: v for k, v in d.get("meta", {}).items() if not isinstance(v, (list, dict))}
    entries = [e for k in ("train", "test") for e in d.get(k, [])]
    rep["entry_keys"] = sorted({k for e in entries for k in e})
    rep["first_category_file"] = _mask(first)
    rep["n_entries"] = {k: len(d.get(k, [])) for k in ("train", "test")}
    rep["anomaly_class_counts"] = dict(Counter(e.get("anomaly_class") for e in entries))
    mc = Counter((e.get("anomaly_class") == "OK", e.get("mask_path") is None) for e in entries)
    rep["mask_null_by_class"] = {f"ok={a},mask_null={b}": n for (a, b), n in mc.items()}
    rep["image_path_patterns"] = dict(Counter(_mask(e["image_path"]) for e in entries).most_common(8))
    keys = [SAMPLE.search(Path(e["image_path"]).name) for e in entries]
    rep["sample_regex_matches"] = int(sum(k is not None for k in keys))
    rep["cameras"] = dict(Counter(k.group(2) for k in keys if k))
    per_sample = Counter(k.group(1) for k in keys if k)
    rep["images_per_sample"] = dict(Counter(per_sample.values()))
    # labels inside one sample: does every view of a defective object carry the defect label?
    lab = {}
    for e, k in zip(entries, keys, strict=True):
        if k:
            lab.setdefault(k.group(1), set()).add(e.get("anomaly_class") == "OK")
    rep["samples_with_mixed_labels"] = int(sum(len(v) > 1 for v in lab.values()))
    # one category archive: names and image size only
    cat = Path(first).stem
    az = hf_file(p, f"{c['resolution']}/{cat}.zip", tmp)
    rep["archive_category"] = cat
    rep["archive_bytes"] = az.stat().st_size
    with zipfile.ZipFile(az) as z:
        imgs = [n for n in z.namelist() if n.lower().endswith(IMAGE_EXT)]
        rep["archive_images"] = len(imgs)
        rep["archive_name_patterns"] = dict(Counter(_mask(n) for n in imgs).most_common(8))
        base = {Path(n).name for n in imgs}
        rep["annotated_images_found_in_archive"] = int(sum(Path(e["image_path"]).name in base for e in entries))
        with Image.open(io.BytesIO(z.read(imgs[0]))) as im:
            rep["image_size"] = list(im.size)
            rep["image_mode"] = im.mode
    az.unlink()
    out = path("results", "realiad_inspect.json")
    out.write_text(json.dumps(rep, indent=2, default=str))
    print(json.dumps(rep, indent=2, default=str))


def categories(p: dict) -> list[str]:
    from huggingface_hub import list_repo_files

    c = cfg(p)
    files = list_repo_files(c["repo_id"], repo_type="dataset", revision=c.get("revision"), token=_token())
    return sorted(Path(f).stem for f in files if f.startswith(c["resolution"] + "/") and f.endswith(".zip"))


def read_category(zip_path: Path, entries: list[dict], size: int) -> tuple[list[dict], list[np.ndarray]]:
    by_name = {}
    for e in entries:
        by_name.setdefault(Path(e["image_path"]).name, e)
    rows, images = [], []
    with zipfile.ZipFile(zip_path) as z:
        for n in sorted(z.namelist()):
            e = by_name.get(Path(n).name)
            k = SAMPLE.search(Path(n).name)
            if e is None or k is None or not n.lower().endswith(IMAGE_EXT):
                continue
            data = z.read(n)
            img = Image.open(io.BytesIO(data)).convert("RGB").resize((size, size), Image.BICUBIC)
            cat = e.get("category") or Path(n).parts[0]
            rows.append(
                {
                    "id": f"{cat}/{Path(n).stem}",
                    "category": cat,
                    "label": int(e["anomaly_class"] != "OK"),
                    "anomaly_class": e["anomaly_class"],
                    "condition": k.group(2),
                    "scene": f"{cat}/{k.group(1)}",
                    "source_split": e["_list"],
                    "sha1": hashlib.sha1(data).hexdigest(),  # noqa: S324 (fingerprint only)
                }
            )
            images.append(np.asarray(img, dtype=np.uint8))
    missing = len(by_name) - len(rows)
    if missing:
        raise SystemExit(f"{len(rows)} annotated images found in {zip_path.name}, {missing} missing")
    return rows, images


def features(p: dict, shard: int, device: str = "cpu") -> None:
    import time

    from .features import embed, load_backbone

    c = cfg(p)
    tmp = Path("/tmp/realiad_dl")
    tmp.mkdir(parents=True, exist_ok=True)
    cats = categories(p)
    if c["categories"] != "all":
        cats = [x for x in cats if x in c["categories"]]
    mine = cats[shard :: c["n_shards"]]
    ann = load_annotations(hf_file(p, c["annotations"], tmp), c["annotation_set"])
    model = load_backbone("dinov2_vits14", device=device)
    rows, feats, secs, n_img = [], [], 0.0, 0
    for cat in mine:
        z = hf_file(p, f"{c['resolution']}/{cat}.zip", tmp)
        r, im = read_category(z, ann[cat], p["data"]["image_size"])
        z.unlink()
        t0 = time.perf_counter()
        X = embed(model, "dinov2_vits14", np.stack(im), device)
        secs += time.perf_counter() - t0
        n_img += len(im)
        rows += r
        feats.append(X.astype(np.float32))
        print(f"{cat}: {len(r)} images embedded")
        del im
    d = out_dir(p) / f"shard_{shard}"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(d / "manifest.csv", index=False)
    np.savez_compressed(
        d / "dinov2_vits14.npz", features=np.concatenate(feats), ms_per_image=np.array([secs / n_img * 1000])
    )
    print(f"shard {shard}: {n_img} images, {secs / n_img * 1000:.1f} ms/image")


def combine(p: dict) -> None:
    d = out_dir(p)
    mans, feats, ms = [], [], []
    for k in range(cfg(p)["n_shards"]):
        s = d / f"shard_{k}"
        mans.append(pd.read_csv(s / "manifest.csv"))
        z = np.load(s / "dinov2_vits14.npz")
        feats.append(z["features"])
        ms.append(float(z["ms_per_image"][0]))
    man, X = pd.concat(mans, ignore_index=True), np.concatenate(feats)
    order = np.argsort(man["id"].to_numpy(), kind="stable")
    man, X = man.iloc[order].reset_index(drop=True), X[order]
    if man["id"].duplicated().any():
        raise SystemExit("duplicate image ids across shards")
    man.to_csv(d / "manifest.csv", index=False)
    np.savez_compressed(d / "dinov2_vits14.npz", features=X, ms_per_image=np.array([np.mean(ms)]))
    print(f"combined: {X.shape}")


def counts(p: dict, out: Path) -> None:
    """Aggregate counts only (no file names), safe to publish."""
    d = out_dir(p)
    man = pd.read_csv(d / "manifest.csv")
    t = man.groupby(["category", "condition", "label"]).size().rename("images").reset_index()
    t.to_csv(out, index=False)
    print(t.groupby(["condition", "label"]).images.sum().to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["inspect", "features", "combine", "counts"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="results/realiad_counts.csv")
    a = ap.parse_args()
    p = load_params()
    if a.step == "inspect":
        inspect(p)
    elif a.step == "features":
        features(p, a.shard, a.device)
    elif a.step == "combine":
        combine(p)
    else:
        counts(p, Path(a.out))


if __name__ == "__main__":
    main()
