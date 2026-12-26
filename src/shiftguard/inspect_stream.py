"""Inspection streams for Amendment 35 (docs/AMENDMENT_35.md): the real recorded conditions of the
inspection datasets, put in a fixed order as periods, so the update decision can be tested on visual
inspection and not only on everyday and wildlife photographs.

- m2ad_light: M2AD's ten illuminations in the dataset's own order (I01 ... I10), one per period.
- m2ad_view: M2AD's twelve camera views in their own order (A000 ... A330), one per period.
- realiad: Real-IAD's five camera positions C1 ... C5, one per period.

These are real changes of lighting or camera, not time: each period shows the same kinds of objects
under the next condition. Every physical object (scene) is put wholly in train (70%) or test (30%)
with a fixed seed, so a period's test images never show an object whose images were bought as labels.
One stream per product category, target "defect" (image-level label).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import load_params, path

SOURCES = {"m2ad_light": ("m2ad", "illumination"), "m2ad_view": ("m2ad", "view"), "realiad": ("realiad", "condition")}
SPLIT_SEED = 3535


def stream_table(key: str) -> tuple[pd.DataFrame, np.ndarray]:
    src, col = SOURCES[key]
    d = path(load_params()["external"][src]["dir"], "x").parent
    man = pd.read_csv(d / "manifest.csv")
    X = np.load(d / "dinov2_vits14.npz")["features"]
    levels = sorted(man[col].unique())
    scenes = np.array(sorted(man["scene"].unique()))
    rng = np.random.default_rng(SPLIT_SEED)
    test_scenes = set(rng.choice(scenes, int(round(0.3 * len(scenes))), replace=False))
    out = pd.DataFrame(
        {
            "category": man["category"].to_numpy(),
            "label": np.where(man["label"].to_numpy() == 1, "defect", "good"),
            "bucket": man[col].map({v: i + 1 for i, v in enumerate(levels)}).to_numpy(),
            "split": np.where(man["scene"].isin(test_scenes), "test", "train"),
        }
    )
    return out, X


def category_table(key: str, category: str) -> tuple[pd.DataFrame, np.ndarray]:
    man, X = stream_table(key)
    keep = (man["category"] == category).to_numpy()
    return man[keep].reset_index(drop=True), X[keep]
