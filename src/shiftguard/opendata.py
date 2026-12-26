"""Amendment 40 (docs/AMENDMENT_40.md): two open, non-image streams with real drift.

- ACS: the US Census Bureau's American Community Survey, one-year person files for California,
  2014-2019 and 2021-2023 (the standard 2020 one-year file was not released), one period per year.
  A US federal government work; the Census Bureau asks to be cited as the source and that nobody use the
  data to identify a person. Three one-against-the-rest questions on the same people (the "classes"):
  income above $50,000 (nominal, so inflation alone moves it), employed, and has health insurance.
  Features: a fixed encoding of age, hours, schooling, marital status, class of worker, sex, race,
  occupation group and US birth, with every scale and category list fixed from the first year.
- arXiv: arXiv's metadata (CC0 1.0), first-version years 2015-2024, one period per year. Label: a paper's
  primary category; the ten most frequent primary categories over those years. Features: a TF-IDF
  vocabulary and a 256-dimension SVD fitted on the first year's training papers only and then frozen,
  so later years' new words are invisible to it, as a frozen backbone's are.

Only features and a manifest are kept (in an Actions cache); nothing is published but results.

  python -m shiftguard.opendata acs-fetch
  python -m shiftguard.opendata acs-build
  python -m shiftguard.opendata arxiv-fetch
  python -m shiftguard.opendata arxiv-build
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile

import numpy as np
import pandas as pd

from .config import load_params, path

ACS_URL = "https://www2.census.gov/programs-surveys/acs/data/pums/{year}/1-Year/csv_p{state}.zip"
ACS_COLS = ["AGEP", "WKHP", "SCHL", "MAR", "COW", "SEX", "RAC1P", "OCCP", "POBP", "PINCP", "ESR", "HICOV"]
HF_TREE = "https://huggingface.co/api/datasets/librarian-bots/arxiv-metadata-snapshot/tree/main/data"
HF_FILE = "https://huggingface.co/datasets/librarian-bots/arxiv-metadata-snapshot/resolve/main/{name}"


def cfg() -> dict:
    return load_params()["opendata"]


def _get(url: str) -> bytes:
    from .wcs import _get as get

    return get(url)


# ---------------------------------------------------------------- ACS
def acs_fetch() -> None:
    c = cfg()["acs"]
    d = path(c["dir"], "raw", "x").parent
    d.mkdir(parents=True, exist_ok=True)
    for year in c["years"]:
        f = d / f"{year}.csv.gz"
        if f.exists():
            continue
        z = zipfile.ZipFile(io.BytesIO(_get(ACS_URL.format(year=year, state=c["state"]))))
        name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        with z.open(name) as fh:
            df = pd.read_csv(fh, usecols=lambda col: col in ACS_COLS, dtype=str)
        df = df.apply(lambda col: pd.to_numeric(col.str.strip(), errors="coerce"))  # blanks are "not asked"
        df.to_csv(f, index=False, compression="gzip")
        print(year, len(df), flush=True)


def acs_build() -> None:
    """Sample `per_year` adults (age 18+) per year with a seed, encode, and split 70/30 by a hash."""
    c = cfg()["acs"]
    d = path(c["dir"], "x").parent
    rng = np.random.default_rng(c["sample_seed"])
    frames = []
    for i, year in enumerate(c["years"]):
        df = pd.read_csv(d / "raw" / f"{year}.csv.gz")
        df = df[df.AGEP >= 18].reset_index(drop=True)
        df = df.iloc[np.sort(rng.choice(len(df), min(c["per_year"], len(df)), replace=False))]
        df["bucket"], df["year"] = i + 1, year
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["OCCG"] = (df.OCCP.fillna(-100) // 100).astype(int)  # occupation group; codes changed in 2018 (real)
    df["USB"] = (df.POBP < 100).astype(int)  # born in a US state
    first = df[df.bucket == 1]
    num = {k: (float(first[k].fillna(0).mean()), float(first[k].fillna(0).std() or 1.0)) for k in ("AGEP", "WKHP")}
    cats = {k: sorted(first[k].fillna(-1).astype(int).unique()) for k in ("SCHL", "MAR", "COW", "SEX", "RAC1P")}
    cats["OCCG"] = sorted(first["OCCG"].unique())
    cols = [((df[k].fillna(0) - m) / s).to_numpy()[:, None] for k, (m, s) in num.items()]
    for k, levels in cats.items():  # a value not seen in the first year gets an all-zero block
        v = df[k].fillna(-1).astype(int).to_numpy()
        cols.append((v[:, None] == np.array(levels)[None, :]).astype(float))
    cols.append(df[["USB"]].to_numpy(float))
    X = np.hstack(cols).astype(np.float32)
    h = (np.arange(len(df)) * 2654435761) % 2**32 / 2**32
    man = pd.DataFrame(
        {
            "bucket": df.bucket.to_numpy(),
            "year": df.year.to_numpy(),
            "split": np.where(h < 0.3, "test", "train"),
            "income": np.where(df.PINCP.fillna(0) > 50000, "yes", "no"),
            "employed": np.where(df.ESR.isin([1, 2, 4, 5]), "yes", "no"),
            "insured": np.where(df.HICOV == 1, "yes", "no"),
        }
    )
    man.to_csv(d / "manifest.csv", index=False)
    np.savez_compressed(d / "features.npz", features=X)
    print(
        json.dumps({"rows": len(man), "dims": X.shape[1], **{t: float((man[t] == "yes").mean()) for t in c["tasks"]}})
    )


def acs_table(task: str) -> tuple[pd.DataFrame, np.ndarray]:
    d = path(cfg()["acs"]["dir"], "x").parent
    man = pd.read_csv(d / "manifest.csv")
    X = np.load(d / "features.npz")["features"]
    out = man[["bucket", "split"]].copy()
    out["label"] = man[task]
    return out, X


# ---------------------------------------------------------------- arXiv
def arxiv_fetch() -> None:
    import requests

    c = cfg()["arxiv"]
    d = path(c["dir"], "raw", "x").parent
    d.mkdir(parents=True, exist_ok=True)
    tree = requests.get(HF_TREE, timeout=60).json()
    for e in tree:
        if not e["path"].endswith(".parquet"):
            continue
        f = d / e["path"].rsplit("/", 1)[-1]
        if not f.exists():
            f.write_bytes(_get(HF_FILE.format(name=e["path"])))
            print(f.name, f.stat().st_size, flush=True)


def arxiv_build() -> None:
    """Primary category = first listed; year = year of the first version. The ten most frequent primary
    categories over the years are the labels; at most `per_class_year` papers per label and year (seeded)."""
    import pyarrow.parquet as pq
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    c = cfg()["arxiv"]
    d = path(c["dir"], "x").parent
    parts = []
    for f in sorted((d / "raw").glob("*.parquet")):
        t = pq.read_table(f, columns=["id", "categories", "versions", "title", "abstract"]).to_pandas()
        t["primary"] = t.categories.str.split().str[0]
        t["year"] = pd.to_datetime(
            t.versions.map(lambda v: v[0]["created"] if len(v) else None), errors="coerce", utc=True
        ).dt.year
        parts.append(t[t.year.between(c["first_year"], c["last_year"])][["id", "primary", "year", "title", "abstract"]])
    t = pd.concat(parts, ignore_index=True)
    top = t.primary.value_counts().index[: c["n_labels"]].tolist()
    t = t[t.primary.isin(top)]
    rng = np.random.default_rng(c["sample_seed"])
    keep = []
    for (_, _), g in t.groupby(["primary", "year"], sort=True):
        keep.append(g.index.to_numpy()[np.sort(rng.choice(len(g), min(c["per_class_year"], len(g)), replace=False))])
    t = t.loc[np.concatenate(keep)].sort_values(["year", "id"]).reset_index(drop=True)
    t["bucket"] = t.year - c["first_year"] + 1
    h = (np.arange(len(t)) * 2654435761) % 2**32 / 2**32
    t["split"] = np.where(h < 0.3, "test", "train")
    text = (t.title.fillna("") + ". " + t.abstract.fillna("")).str.replace(r"\s+", " ", regex=True)
    fit = (t.bucket == 1) & (t.split == "train")
    vec = TfidfVectorizer(max_features=50000, min_df=3, sublinear_tf=True, stop_words="english").fit(text[fit])
    svd = TruncatedSVD(256, algorithm="arpack", random_state=0).fit(vec.transform(text[fit]))
    X = svd.transform(vec.transform(text)).astype(np.float32)
    t[["bucket", "split", "primary", "year"]].rename(columns={"primary": "label"}).to_csv(
        d / "manifest.csv", index=False
    )
    np.savez_compressed(d / "features.npz", features=X)
    print(json.dumps({"rows": len(t), "labels": top, "per_year": t.groupby("year").size().to_dict()}))


def arxiv_table() -> tuple[pd.DataFrame, np.ndarray]:
    d = path(cfg()["arxiv"]["dir"], "x").parent
    return pd.read_csv(d / "manifest.csv"), np.load(d / "features.npz")["features"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["acs-fetch", "acs-build", "arxiv-fetch", "arxiv-build"])
    a = ap.parse_args()
    {"acs-fetch": acs_fetch, "acs-build": acs_build, "arxiv-fetch": arxiv_fetch, "arxiv-build": arxiv_build}[a.cmd]()
