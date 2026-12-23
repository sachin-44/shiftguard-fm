"""FMoW (Functional Map of the World; Christie et al., CVPR 2018), WILDS version 1.1 (Koh et al., 2021):
satellite images from 2002 to 2017 with 62 land-use categories. Licensed under the Functional Map of the
World Challenge Public License (NonCommercial, ShareAlike, attribution). Wild-Time (Yao et al., NeurIPS
2022) uses it as a time-ordered benchmark on which accuracy falls over the years.

The WILDS archive (about 54 GB) is too big for a free runner's disk, so it is read as a stream: every image
whose index falls in the chosen residue class (index mod `mod` == `rem`) is embedded with a frozen backbone
as it passes, and the metadata files are kept when they pass. Nothing else is written. The features and
metadata stay in an encrypted Actions cache (they are derived from licensed material and are not
published); only aggregate counts and results are published.

  python -m shiftguard.fmow stream --url <WILDS fmow v1.1 URL> --mod 8 --rem 0 --out data/external/fmow
  python -m shiftguard.fmow manifest --out data/external/fmow     # years, categories, regions, splits
"""

from __future__ import annotations

import argparse
import io
import re
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

IMG = re.compile(r"(?:^|/)images/rgb_img_(\d+)\.png$")
KEEP = ("rgb_metadata.csv", "country_code_mapping.csv")


class ResumingReader(io.RawIOBase):
    """A read-only stream over an HTTP download that reconnects where it stopped (HTTP Range) when the
    connection drops; if the server ignores the Range header, the bytes already read are skipped."""

    def __init__(self, url: str, tries: int = 40):
        self.url, self.pos, self.tries, self.resp, self.it, self.total = url, 0, tries, None, None, None

    def _open(self):
        import requests

        h = {"Range": f"bytes={self.pos}-"} if self.pos else {}
        self.resp = requests.get(self.url, headers=h, stream=True, timeout=120)
        self.resp.raise_for_status()
        if self.total is None:  # the full size, so that an early end of the body counts as a dropped connection
            cr = self.resp.headers.get("Content-Range", "")
            cl = self.resp.headers.get("Content-Length")
            self.total = int(cr.split("/")[-1]) if "/" in cr else (int(cl) + self.pos if cl else None)
        if self.pos and self.resp.status_code != 206:  # no range support: skip what was already read
            skip = self.pos
            for chunk in self.resp.iter_content(1 << 16):
                if skip <= len(chunk):
                    self._left = chunk[skip:]
                    break
                skip -= len(chunk)
        else:
            self._left = b""
        self.it = self.resp.iter_content(1 << 16)
        print(f"connected at byte {self.pos} (HTTP {self.resp.status_code})", flush=True)

    def readable(self):
        return True

    def readinto(self, b):
        for attempt in range(self.tries):
            try:
                if self.it is None:
                    self._open()
                data = self._left or next(self.it, b"")
                self._left = b""
                if not data and self.total is not None and self.pos < self.total:
                    raise ConnectionError(f"body ended at {self.pos} of {self.total} bytes")
                n = min(len(b), len(data))
                b[:n] = data[:n]
                self._left = data[n:]
                self.pos += n
                return n
            except Exception as e:  # dropped connection: reconnect from self.pos, backing off up to 5 minutes
                code = getattr(getattr(e, "response", None), "status_code", None)
                print(
                    f"reconnecting after {type(e).__name__} (HTTP {code}) at byte {self.pos} (try {attempt + 1})",
                    flush=True,
                )
                self.it = None
                time.sleep(min(300, 15 * (attempt + 1)))
        raise OSError("download failed after retries")


def stream(
    out: str, mod: int, rem: int, backbone: str = "dinov2_vits14", batch: int = 64, url: str | None = None
) -> None:
    from PIL import Image

    from .features import embed, load_backbone

    d = Path(out)
    d.mkdir(parents=True, exist_ok=True)
    model = load_backbone(backbone)
    idx, feats, buf, bidx = [], [], [], []
    t0, n_seen = time.time(), 0

    def flush():
        if buf:
            feats.append(embed(model, backbone, np.stack(buf)))
            idx.extend(bidx)
            buf.clear()
            bidx.clear()

    src = io.BufferedReader(ResumingReader(url), 1 << 20) if url else sys.stdin.buffer
    with tarfile.open(fileobj=src, mode="r|*") as tf:
        for m in tf:
            if not m.isfile():
                continue
            name = Path(m.name).name
            if name in KEEP:
                (d / name).write_bytes(tf.extractfile(m).read())
                print("kept", m.name, flush=True)
                continue
            g = IMG.search(m.name)
            if not g:
                continue
            n_seen += 1
            i = int(g.group(1))
            if i % mod != rem:
                continue
            img = Image.open(io.BytesIO(tf.extractfile(m).read())).convert("RGB")
            if img.size != (224, 224):
                img = img.resize((224, 224), Image.BICUBIC)
            buf.append(np.asarray(img))
            bidx.append(i)
            if len(buf) == batch:
                flush()
                if len(idx) % (batch * 50) == 0:
                    print(f"{len(idx)} embedded, {n_seen} images seen, {time.time() - t0:.0f} s", flush=True)
        flush()
    X = np.concatenate(feats).astype(np.float32)
    np.savez_compressed(d / f"{backbone}_r{rem}.npz", idx=np.array(idx, dtype=np.int64), features=X)
    print(f"done: {len(idx)} embedded of {n_seen} images, {time.time() - t0:.0f} s", flush=True)


def manifest(out: str, backbone: str = "dinov2_vits14") -> pd.DataFrame:
    """One row per embedded image: WILDS index, year, category, region; rows marked `seq` are dropped by
    WILDS before indexing, so the index refers to the metadata without them (as in the WILDS loader)."""
    d = Path(out)
    meta = pd.read_csv(d / "rgb_metadata.csv")
    meta = meta[meta["split"] != "seq"].reset_index(drop=True)
    cmap = pd.read_csv(d / "country_code_mapping.csv")
    region = dict(zip(cmap["alpha-3"], cmap["region"], strict=False))
    meta["year"] = meta["timestamp"].astype(str).str[:4].astype(int)  # ISO 8601 strings, mixed precision
    meta["region"] = meta["country_code"].map(region).fillna("Other")
    parts = sorted(d.glob(f"{backbone}_r*.npz"))
    ids = np.concatenate([np.load(f)["idx"] for f in parts])
    X = np.concatenate([np.load(f)["features"] for f in parts])
    order = np.argsort(ids)
    ids, X = ids[order], X[order]
    man = meta.loc[ids, ["year", "category", "region", "split"]].reset_index().rename(columns={"index": "idx"})
    np.savez_compressed(d / f"{backbone}.npz", features=X)
    man.to_csv(d / "manifest.csv", index=False)
    print(man.groupby("year").size().to_dict())
    return man


def stream_table(backbone: str = "dinov2_vits14"):
    """The embedded images as Amendment 26's stream code expects them: `bucket` is the period (the years up to
    `first_year_max` form period 1, then one period per year), `split` is train or test (a fixed 80/20 split
    by a hash of the WILDS index, the same for every seed), and `label` is the land-use category."""
    from .config import load_params, path

    c = load_params()["fmow"]
    d = path(c["dir"], "x").parent
    man = pd.read_csv(d / "manifest.csv")
    X = np.load(d / f"{backbone}.npz")["features"]
    keep = man.year <= c["last_year"]
    man, X = man[keep].reset_index(drop=True), X[keep.to_numpy()]
    man["bucket"] = np.where(man.year <= c["first_year_max"], 1, man.year - c["first_year_max"] + 1)
    h = (man.idx.to_numpy() * 2654435761) % 2**32 / 2**32  # Knuth multiplicative hash: fixed, seed-free
    man["split"] = np.where(h < c["test_share"], "test", "train")
    man["label"] = man.category
    return man[["bucket", "split", "label", "year", "region", "idx"]], X


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--out", default="data/external/fmow")
    ap.add_argument("--mod", type=int, default=8)
    ap.add_argument("--rem", type=int, default=0)
    ap.add_argument("--backbone", default="dinov2_vits14")
    ap.add_argument("--url")
    a = ap.parse_args()
    if a.cmd == "stream":
        stream(a.out, a.mod, a.rem, a.backbone, url=a.url)
    else:
        manifest(a.out, a.backbone)
