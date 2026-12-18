"""External dataset: M2AD, real camera and lighting changes (Amendment 7, docs/AMENDMENT_7.md).

M2AD (Cheng et al., 2025; Hugging Face `ChengYuQi99/M2AD`, Apache-2.0 per its dataset card)
photographs each specimen from 12 camera views under 10 illuminations. Nothing from it is
committed or published here: jobs read it straight from Hugging Face.

  inspect   read the annotation archive, the zip directory of ONE category and the size of one
            image, and write results/m2ad_inspect.json: structure only (counts, field names,
            file-name patterns with digits masked, the distinct values of each number in them).
            No image is embedded and nothing is run.

  python -m shiftguard.m2ad inspect

The feature, combine and world-building steps are added with the data note of Amendment 7,
after the inspection and before any feature exists.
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

from PIL import Image

from .config import load_params, path

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["inspect"])
    a = ap.parse_args()
    p = load_params()
    if a.step == "inspect":
        inspect(p)


if __name__ == "__main__":
    main()
