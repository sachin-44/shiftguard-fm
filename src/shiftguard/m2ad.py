"""External dataset: M2AD, real camera and lighting changes (Amendment 7, docs/AMENDMENT_7.md).

M2AD (Cheng et al., 2025; Hugging Face `ChengYuQi99/M2AD`, Apache-2.0 per its dataset card)
photographs each specimen from 12 camera views under 10 illuminations. Nothing from it is
committed or published here: jobs read it straight from Hugging Face.

  inspect   read the annotation archive, the zip directory of ONE category and the size of one
            image, and write results/m2ad_inspect.json: structure only (counts, field names,
            file-name patterns with digits masked, the distinct values of each number in them).
            No image is embedded and nothing is run.

  features  for ONE category (shard k = k-th category in sorted order): read its zip straight
            from Hugging Face (ranged reads, nothing stored), keep the images the annotation
            lists, resize to 224 x 224, embed with frozen DINOv2-S/14, write
            data/external/m2ad/shard_<k>/{manifest.csv, dinov2_vits14.npz}
  combine   join the shards into data/external/m2ad/{manifest.csv, dinov2_vits14.npz}
  worlds    write the two declared worlds (docs/AMENDMENT_7.md, section 3) in the layout
            simulate.build_external_world reads: m2ad_view (views 1-6 of 12 before the change,
            7-12 after) and m2ad_light (illuminations 1-5 of 10 before, 6-10 after)
  counts    aggregate counts (category x view x illumination x label) for publication

  python -m shiftguard.m2ad inspect
  python -m shiftguard.m2ad features --shard 0
  python -m shiftguard.m2ad combine
  python -m shiftguard.m2ad worlds
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .config import load_params, path

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
# <category>/<Good|NG>/<specimen>/A<view angle>_I<illumination>.png (recorded by the inspection)
NAME = re.compile(r"^([^/]+)/(Good|NG)/([^/]+)/A([0-9]{3})_I([0-9]{2})\.png$")
WORLDS = {"m2ad_view": "view", "m2ad_light": "illumination"}


def cfg(p: dict) -> dict:
    return p["external"]["m2ad"]


def _mask(s: str) -> str:
    return re.sub(r"\d+", "#", s)


def _numbers(names: list[str], top: int = 12) -> dict:
    """For each masked pattern, the distinct values of each number in it (structure only), so the
    view and illumination numbering can be read without looking at any image."""
    pats = Counter(_mask(n) for n in names)
    out = {}
    for pat, count in pats.most_common(top):
        vals: dict[int, set] = defaultdict(set)
        for n in names:
            if _mask(n) == pat:
                for i, v in enumerate(re.findall(r"\d+", n)):
                    vals[i].add(v)
        out[pat] = {
            "count": count,
            "numbers": {
                str(i): (sorted(v, key=lambda x: (len(x), x)) if len(v) <= 24 else f"{len(v)} distinct values")
                for i, v in sorted(vals.items())
            },
        }
    return out


def _sha256(f: Path) -> str:
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        while chunk := fh.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def _json_shape(x, depth: int = 0):
    """Keys and value types of a JSON document, with string values masked; lists summarised."""
    if depth > 4:
        return type(x).__name__
    if isinstance(x, dict):
        keys = list(x)
        if len(keys) > 30:
            return {"dict_with_keys": len(keys), "key_patterns": dict(Counter(_mask(k) for k in keys).most_common(8))}
        return {k: _json_shape(v, depth + 1) for k, v in x.items()}
    if isinstance(x, list):
        return {"list_len": len(x), "first": _json_shape(x[0], depth + 1) if x else None}
    if isinstance(x, str):
        return "str:" + _mask(x)[:80]
    return type(x).__name__


def inspect(p: dict) -> None:
    from huggingface_hub import HfApi, HfFileSystem, hf_hub_download

    c = cfg(p)
    info = HfApi().dataset_info(c["repo_id"], revision=c.get("revision"), files_metadata=True)
    files = {s.rfilename: s.size for s in info.siblings}
    card = getattr(info, "card_data", None) or {}
    rep: dict = {
        "repo_id": c["repo_id"],
        "sha": info.sha,
        "gated": getattr(info, "gated", None),
        "private": getattr(info, "private", None),
        "license": card.get("license") if hasattr(card, "get") else None,
        "files": files,
    }
    tmp = Path("/tmp/m2ad_inspect")
    tmp.mkdir(parents=True, exist_ok=True)
    jz = Path(hf_hub_download(c["repo_id"], c["annotations"], repo_type="dataset", revision=info.sha, local_dir=tmp))
    rep["annotations_sha256"] = _sha256(jz)
    with zipfile.ZipFile(jz) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        rep["annotation_members"] = len(names)
        rep["annotation_patterns"] = _numbers(names)
        js = sorted(n for n in names if n.endswith(".json"))
        rep["json_files"] = len(js)
        if js:
            d = json.loads(z.read(js[0]))
            rep["first_json"] = _mask(js[0])
            rep["first_json_shape"] = _json_shape(d)
            # every string value in every json, masked: which fields carry views, lights and labels
            strs: Counter = Counter()
            keys: Counter = Counter()

            def walk(x, k=""):
                if isinstance(x, dict):
                    for kk, v in x.items():
                        keys[kk if not re.search(r"\d", kk) else _mask(kk)] += 1
                        walk(v, kk)
                elif isinstance(x, list):
                    for v in x:
                        walk(v, k)
                elif isinstance(x, str):
                    strs[f"{k}={_mask(x)[:60]}"] += 1

            for n in js:
                walk(json.loads(z.read(n)))
            rep["json_key_counts"] = dict(keys.most_common(40))
            rep["json_string_value_patterns"] = dict(strs.most_common(40))
    cats = sorted(Path(f).stem for f in files if f.endswith(".zip") and f != c["annotations"])
    rep["categories"] = cats
    cat = cats[0]
    fs = HfFileSystem()
    with fs.open(f"datasets/{c['repo_id']}@{info.sha}/{cat}.zip", "rb", block_size=1 << 20) as fh:
        with zipfile.ZipFile(fh) as z:
            infos = z.infolist()
            members = [i.filename for i in infos if not i.is_dir()]
            imgs = [n for n in members if n.lower().endswith(IMAGE_EXT)]
            rep["archive_category"] = cat
            rep["archive_members"] = len(members)
            rep["archive_images"] = len(imgs)
            rep["archive_other_members"] = dict(
                Counter(_mask(n) for n in members if n not in set(imgs)).most_common(10)
            )
            rep["archive_image_patterns"] = _numbers(imgs)
            rep["archive_dirs_depth"] = dict(Counter(n.count("/") for n in imgs))
            with Image.open(io.BytesIO(z.read(imgs[0]))) as im:
                rep["image_size"] = list(im.size)
                rep["image_mode"] = im.mode
                rep["image_format"] = im.format
    out = path("results", "m2ad_inspect.json")
    out.write_text(json.dumps(rep, indent=2, default=str))
    print(json.dumps(rep, indent=2, default=str))


def out_dir(p: dict, key: str = "m2ad") -> Path:
    d = path(p["external"][key]["dir"], "x").parent
    d.mkdir(parents=True, exist_ok=True)
    return d


def annotations(p: dict, dest: Path) -> list[dict]:
    """Every entry of the official annotation (train and test lists pooled, as for Real-IAD)."""
    from huggingface_hub import hf_hub_download

    c = cfg(p)
    jz = hf_hub_download(c["repo_id"], c["annotations"], repo_type="dataset", revision=c["revision"], local_dir=dest)
    with zipfile.ZipFile(jz) as z:
        d = json.loads(z.read(c["annotation_file"]))
    return [{**e, "_list": k} for k in ("train", "test") for cat in sorted(d[k]) for e in d[k][cat]]


def _row(e: dict) -> dict:
    m = NAME.match(e["img_path"])
    if m is None:
        raise SystemExit(f"unexpected image path pattern: {_mask(e['img_path'])}")
    cat, _, spec, view, light = m.groups()
    return {
        "id": e["img_path"][: -len(".png")],
        "category": cat,
        "label": int(e["image_anomaly"]),  # the per-image label (declared rule, data note)
        "object_anomaly": int(e["object_anomaly"]),
        "view": f"A{view}",
        "illumination": f"I{light}",
        "condition": f"A{view}_I{light}",
        "scene": f"{cat}/{spec}",
        "source_split": e["_list"],
    }


def _decode(data: bytes, size: int) -> np.ndarray:
    img = Image.open(io.BytesIO(data)).convert("RGB").resize((size, size), Image.BICUBIC)
    return np.asarray(img, dtype=np.uint8)


def features(p: dict, shard: int, device: str = "cpu") -> None:
    import time
    from concurrent.futures import ThreadPoolExecutor

    from huggingface_hub import HfFileSystem

    from .features import embed, load_backbone

    c = cfg(p)
    tmp = Path("/tmp/m2ad_dl")
    tmp.mkdir(parents=True, exist_ok=True)
    ann = annotations(p, tmp)
    cats = sorted({e["cls_name"] for e in ann})
    cat = cats[shard]
    wanted = {e["img_path"]: _row(e) for e in ann if e["cls_name"] == cat}
    model = load_backbone("dinov2_vits14", device=device)
    size = p["data"]["image_size"]
    fs = HfFileSystem()
    rows, feats, secs, chunk = [], [], 0.0, []
    sha = {}

    def flush() -> None:
        nonlocal secs
        names = [n for n, _ in chunk]
        with ThreadPoolExecutor(4) as ex:
            ims = list(ex.map(lambda nd: _decode(nd[1], size), chunk))
        t0 = time.perf_counter()
        feats.append(embed(model, "dinov2_vits14", np.stack(ims), device).astype(np.float32))
        secs += time.perf_counter() - t0
        rows.extend(wanted[n] for n in names)
        chunk.clear()

    url = f"datasets/{c['repo_id']}@{c['revision']}/{cat}.zip"
    with fs.open(url, "rb", block_size=64 << 20, cache_type="readahead") as fh, zipfile.ZipFile(fh) as z:
        infos = sorted((i for i in z.infolist() if i.filename in wanted), key=lambda i: i.header_offset)
        for k, info in enumerate(infos):
            data = z.read(info)
            sha[info.filename] = hashlib.sha1(data).hexdigest()  # noqa: S324 (fingerprint only)
            chunk.append((info.filename, data))
            if len(chunk) == 512:
                flush()
                print(f"{cat}: {k + 1}/{len(infos)}", flush=True)
        if chunk:
            flush()
    if len(rows) != len(wanted):
        raise SystemExit(f"{cat}: {len(rows)} of {len(wanted)} annotated images found in the archive")
    man = pd.DataFrame(rows)
    man["sha1"] = [sha[r + ".png"] for r in man["id"]]
    d = out_dir(p) / f"shard_{shard}"
    d.mkdir(parents=True, exist_ok=True)
    man.to_csv(d / "manifest.csv", index=False)
    np.savez_compressed(
        d / "dinov2_vits14.npz", features=np.concatenate(feats), ms_per_image=np.array([secs / len(man) * 1000])
    )
    print(f"{cat}: {len(man)} images, {secs / len(man) * 1000:.1f} ms/image (embedding)")


def combine(p: dict) -> None:
    d = out_dir(p)
    mans, feats, ms = [], [], []
    for s in sorted(d.glob("shard_*"), key=lambda x: int(x.name.split("_")[1])):
        mans.append(pd.read_csv(s / "manifest.csv"))
        z = np.load(s / "dinov2_vits14.npz")
        feats.append(z["features"])
        ms.append(float(z["ms_per_image"][0]))
    man, X = pd.concat(mans, ignore_index=True), np.concatenate(feats)
    order = np.argsort(man["id"].to_numpy(), kind="stable")
    man, X = man.iloc[order].reset_index(drop=True), X[order]
    if man["id"].duplicated().any():
        raise SystemExit("duplicate image ids across shards")
    if man["category"].nunique() != len(mans):
        raise SystemExit("a shard holds more than one category")
    man.to_csv(d / "manifest.csv", index=False)
    np.savez_compressed(d / "dinov2_vits14.npz", features=X, ms_per_image=np.array([np.mean(ms)]))
    print(f"combined: {X.shape}, {man['category'].nunique()} categories")


def worlds(p: dict) -> dict:
    """The two declared worlds: the first half of the dataset's own sorted views (illuminations)
    is the reference ("ref"), the second half the change ("shift")."""
    src = out_dir(p)
    man = pd.read_csv(src / "manifest.csv")
    mapping = {}
    for key, col in WORLDS.items():
        levels = sorted(man[col].unique())
        ref = levels[: len(levels) // 2]
        w = man.copy()
        w["condition"] = np.where(w[col].isin(ref), "ref", "shift")
        d = out_dir(p, key)
        w.to_csv(d / "manifest.csv", index=False)
        f = d / "dinov2_vits14.npz"
        if f.is_symlink() or f.exists():
            f.unlink()
        f.symlink_to((src / "dinov2_vits14.npz").resolve())
        mapping[key] = {"by": col, "before": ref, "after": levels[len(levels) // 2 :]}
    print(json.dumps(mapping))
    return mapping


def counts(p: dict, out: Path) -> None:
    """Aggregate counts only (no file names), safe to publish."""
    man = pd.read_csv(out_dir(p) / "manifest.csv")
    t = man.groupby(["category", "view", "illumination", "label"]).size().rename("images").reset_index()
    t.to_csv(out, index=False)
    print(man.groupby("label").size().to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["inspect", "features", "combine", "worlds", "counts"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="results/m2ad_counts.csv")
    a = ap.parse_args()
    p = load_params()
    if a.step == "inspect":
        inspect(p)
    elif a.step == "features":
        features(p, a.shard, a.device)
    elif a.step == "combine":
        combine(p)
    elif a.step == "worlds":
        worlds(p)
    else:
        counts(p, Path(a.out))


if __name__ == "__main__":
    main()
