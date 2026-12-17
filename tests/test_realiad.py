"""Amendment 5 plumbing on synthetic data (no Real-IAD file is needed or stored)."""

import io
import zipfile

import numpy as np
import pandas as pd
from PIL import Image

from shiftguard import realiad
from shiftguard.config import load_params
from shiftguard.simulate import EXTERNAL_SCENARIOS, build_external_world, make_stream


def test_sample_key_and_camera_come_from_the_file_name():
    k = realiad.SAMPLE.search("toy_brick_0012_NG_C4_20231105120000.jpg")
    assert k.group(1) == "toy_brick_0012_NG" and k.group(2) == "C4"


def test_read_category_keeps_annotated_images_and_groups_views_by_object(tmp_path):
    z = tmp_path / "toy.zip"
    entries = []
    with zipfile.ZipFile(z, "w") as f:
        for s, cls in ((1, "OK"), (2, "AK")):
            for c in range(1, 6):
                name = f"toy/{cls}/S{s:04d}/toy_{s:04d}_{cls}_C{c}_20231105.jpg"
                buf = io.BytesIO()
                Image.new("RGB", (32, 32), (s * 40, c * 30, 0)).save(buf, "JPEG")
                f.writestr(name, buf.getvalue())
                entries.append({"category": "toy", "anomaly_class": cls, "image_path": name, "_list": "test"})
        f.writestr("toy/extra_not_annotated.jpg", buf.getvalue())
    rows, images = realiad.read_category(z, entries, 16)
    man = pd.DataFrame(rows)
    assert len(man) == 10 and images[0].shape == (16, 16, 3)
    assert man.groupby("scene").condition.nunique().eq(5).all()
    assert man.loc[man.anomaly_class == "AK", "label"].eq(1).all() and man.label.sum() == 5


def test_reference_views_train_the_champion_and_other_views_arrive_after_the_change(tmp_path):
    p = load_params()
    rng = np.random.default_rng(0)
    rows, X = [], []
    for o in range(300):
        lab = int(rng.random() < 0.15)
        for c in range(1, 6):
            rows.append(
                {"id": f"o{o}_C{c}", "category": f"k{o % 3}", "label": lab, "condition": f"C{c}", "scene": f"o{o}"}
            )
            X.append(rng.normal(0, 1, 30) + lab * 1.2 + (0.8 if c > 3 else 0.0))
    pd.DataFrame(rows).to_csv(tmp_path / "manifest.csv", index=False)
    np.savez(tmp_path / "dinov2_vits14.npz", features=np.asarray(X, np.float32))
    p["external"]["realiad"] = {**p["external"]["realiad"], "dir": str(tmp_path)}
    p["model"] = {**p["model"], "pca_components": 16}
    p["controller"] = {**p["controller"], "drift_pcs": 10}
    w = build_external_world(p, 900, "realiad")
    cond = pd.read_csv(tmp_path / "manifest.csv")["condition"].to_numpy()
    for s in ("train", "val_cal", "val_gate", "test"):
        assert set(cond[w.idx[s]]) <= {"C1", "C2", "C3"}
    assert set(cond[w.pools["regular"]]) <= {"C1", "C2", "C3"}
    assert set(cond[w.pools["shifted"]]) == {"C4", "C5"}
    stream = make_stream(w, EXTERNAL_SCENARIOS[1], 900)
    assert len(stream) == p["stream"]["n_batches"]
