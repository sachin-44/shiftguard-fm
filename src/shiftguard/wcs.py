"""WCS Camera Traps (Wildlife Conservation Society, via LILA BC; Community Data License Agreement, permissive
variant 1.0): the camera-trap collection that the iWildCam benchmarks (Beery et al., 2020 and 2021; WILDS
iWildCam, Koh et al., 2021) are drawn from. Each photograph carries the date it was taken and the camera
location, so it gives a second real, long-running stream: new camera sites come online over the years and
the frozen model meets animals, scenes and cameras it never saw.

Amendment 30 uses ten labels that occur in every year from 2008 to 2013 (fixed before any result, by
availability alone; LILA withholds photographs of people, so the label human is left out), at most `per_class_year` photographs per label and year (a seeded sample), one period
per year. Photographs are fetched one by one from LILA's public cloud bucket, resized to 224 x 224 and
embedded with the frozen backbone; only features and a manifest are kept, in an encrypted Actions cache.
Only aggregate counts and results are published.

  python -m shiftguard.wcs select                 # manifest of the chosen photographs (deterministic)
  python -m shiftguard.wcs features --part 0 --parts 3
  python -m shiftguard.wcs combine
"""

from __future__ import annotations

import argparse
import collections
import io
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_params, path


def cfg(key: str = "wcs") -> dict:
    """`wcs` (Amendment 30) or `serengeti` (Amendment 33): the same pipeline for two LILA BC collections."""
    return load_params()[key]


def _get(url: str, tries: int = 8) -> bytes:
    import requests

    for a in range(tries):
        try:
            r = requests.get(url, timeout=60)
            if 400 <= r.status_code < 500:  # missing or withheld: no point retrying
                r.raise_for_status()
            r.raise_for_status()
            return r.content
        except Exception as e:  # noqa: BLE001
            code = getattr(getattr(e, "response", None), "status_code", None)
            if a == tries - 1 or (code is not None and 400 <= code < 500):
                raise
            print(f"retry {a + 1} after {type(e).__name__}: {url.rsplit('/', 1)[-1]}", flush=True)
            time.sleep(min(60, 2 ** (a + 1)))
    raise OSError("unreachable")


def _serengeti_rows(z: zipfile.ZipFile, c: dict) -> list[tuple]:
    """Snapshot Serengeti's 5.5 GB metadata JSON holds bare NaN values that strict parsers reject, and it is
    too large to load at once; it is pretty-printed one key per line, so read the annotations line by line.
    Each annotation carries the image id, label and capture time; the location is the id's second part."""
    import re

    kv = re.compile(r'^\s*"(\w+)":\s*(.*?),?\s*$')
    name = [n for n in z.namelist() if n.endswith(".json")][0]
    cats, section, cur, cid = {}, None, {}, None
    labs, when = collections.defaultdict(set), {}
    with z.open(name) as fb:
        for line in io.TextIOWrapper(fb, encoding="utf-8"):
            s = line.strip()
            if s.startswith('"categories"'):
                section = "c"
                continue
            if s.startswith('"images"'):
                section = "i"
                continue
            if s.startswith('"annotations"'):
                section = "a"
                continue
            m = kv.match(line)
            if section == "c" and m:
                k, v = m.groups()
                if k == "id":
                    cid = int(v)
                elif k == "name":
                    cats[cid] = v.strip('"')
            elif section == "a":
                if m:
                    k, v = m.groups()
                    if k in ("image_id", "category_id", "datetime"):
                        cur[k] = v.strip('"')
                elif s.startswith("}"):
                    if "image_id" in cur:
                        labs[cur["image_id"]].add(cats.get(int(cur["category_id"])))
                        when[cur["image_id"]] = cur.get("datetime", "")
                    cur = {}
    years = set(range(c["first_year"], c["last_year"] + 1))
    rows = []
    for iid, lab in labs.items():
        dt = when[iid]
        if len(lab) != 1 or not dt[:4].isdigit() or int(dt[:4]) not in years or next(iter(lab)) not in c["classes"]:
            continue
        rows.append((iid + ".JPG", int(dt[:4]), next(iter(lab)), iid.split("/")[1]))
    return rows


def select(out: str | None = None, key: str = "wcs") -> pd.DataFrame:
    c = cfg(key)
    d = Path(out or path(c["dir"], "x").parent)
    d.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(io.BytesIO(_get(c["metadata_url"])))
    if key == "serengeti":
        return _finish_select(_serengeti_rows(z, c), c, d)
    meta = json.loads(z.read([n for n in z.namelist() if n.endswith(".json")][0]))
    names = {k["id"]: k["name"] for k in meta["categories"]}
    labs = collections.defaultdict(set)
    for a in meta["annotations"]:
        labs[a["image_id"]].add(names[a["category_id"]])
    years = set(range(c["first_year"], c["last_year"] + 1))
    rows = []
    for im in meta["images"]:
        dt = str(im.get("datetime", ""))
        if im.get("corrupt") or not dt[:4].isdigit() or int(dt[:4]) not in years:
            continue
        lab = labs.get(im["id"], set())
        if len(lab) != 1 or next(iter(lab)) not in c["classes"]:
            continue
        rows.append((im["file_name"], int(dt[:4]), next(iter(lab)), str(im.get("location", ""))))
    return _finish_select(rows, c, d)


def _finish_select(rows: list[tuple], c: dict, d: Path) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["file_name", "year", "label", "location"]).sort_values("file_name")
    rng = np.random.default_rng(c.get("sample_seed", 3030))
    keep = []
    for (_y, _l), g in df.groupby(["year", "label"], sort=True):
        n = min(len(g), c["per_class_year"])
        keep.append(g.iloc[np.sort(rng.choice(len(g), n, replace=False))])
    man = pd.concat(keep).reset_index(drop=True)
    man.insert(0, "idx", np.arange(len(man)))
    man.to_csv(d / "manifest.csv", index=False)
    print(man.groupby(["year", "label"]).size().unstack(fill_value=0).to_string(), flush=True)
    return man


def features(
    part: int, parts: int, backbone: str = "dinov2_vits14", batch: int = 64, workers: int = 16, key: str = "wcs"
) -> None:
    from PIL import Image

    from .features import embed, load_backbone

    c = cfg(key)
    d = path(c["dir"], "x").parent
    man = pd.read_csv(d / "manifest.csv")
    man = man[man.idx % parts == part]
    model = load_backbone(backbone)

    def load(fn: str) -> np.ndarray | None:
        try:
            img = Image.open(io.BytesIO(_get(c["image_base"] + fn))).convert("RGB")
        except Exception as e:  # noqa: BLE001  an unreadable photograph is dropped and counted
            print(f"dropped {fn}: {type(e).__name__}", flush=True)
            return None
        return np.asarray(img.resize((224, 224), Image.BICUBIC))

    idx, feats, t0 = [], [], time.time()
    recs = list(zip(man.idx, man.file_name, strict=True))
    with ThreadPoolExecutor(workers) as ex:
        for s in range(0, len(recs), batch):
            chunk = recs[s : s + batch]
            imgs = list(ex.map(load, [f for _, f in chunk]))
            ok = [(i, a) for (i, _), a in zip(chunk, imgs, strict=True) if a is not None]
            if ok:
                feats.append(embed(model, backbone, np.stack([a for _, a in ok])))
                idx.extend(i for i, _ in ok)
            if (s // batch) % 25 == 0:
                print(f"{len(idx)} of {len(recs)} embedded, {time.time() - t0:.0f} s", flush=True)
    X = np.concatenate(feats).astype(np.float32)
    np.savez_compressed(d / f"{backbone}_p{part}.npz", idx=np.array(idx, dtype=np.int64), features=X)
    print(f"done: {len(idx)} of {len(recs)} embedded, {time.time() - t0:.0f} s", flush=True)


def combine(backbone: str = "dinov2_vits14", key: str = "wcs") -> None:
    d = path(cfg(key)["dir"], "x").parent
    parts = [np.load(f) for f in sorted(d.glob(f"{backbone}_p*.npz"))]
    idx = np.concatenate([p["idx"] for p in parts])
    X = np.concatenate([p["features"] for p in parts])
    o = np.argsort(idx)
    np.savez_compressed(d / f"{backbone}.npz", idx=idx[o], features=X[o])
    print(f"combined {len(idx)} features", flush=True)


def stream_table(backbone: str = "dinov2_vits14", key: str = "wcs"):
    """The embedded photographs as Amendment 26's stream code expects them: `bucket` is the year (2008 is
    period 1), `split` is train or test (a fixed split by a hash of the index, the same for every seed),
    and `label` is the species label (or empty)."""
    c = cfg(key)
    d = path(c["dir"], "x").parent
    man = pd.read_csv(d / "manifest.csv")
    f = np.load(d / f"{backbone}.npz")
    man = man.set_index("idx").loc[f["idx"]].reset_index()
    man["bucket"] = man.year - c["first_year"] + 1
    h = (man.idx.to_numpy() * 2654435761) % 2**32 / 2**32  # Knuth multiplicative hash: fixed, seed-free
    man["split"] = np.where(h < c["test_share"], "test", "train")
    return man[["bucket", "split", "label", "year", "location", "idx"]], f["features"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "features", "combine"])
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--backbone", default="dinov2_vits14")
    ap.add_argument("--key", default="wcs", choices=["wcs", "serengeti"])
    a = ap.parse_args()
    if a.cmd == "select":
        select(key=a.key)
    elif a.cmd == "features":
        features(a.part, a.parts, a.backbone, key=a.key)
    else:
        combine(a.backbone, key=a.key)
