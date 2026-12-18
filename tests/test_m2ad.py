"""M2AD parsing and the two declared worlds (docs/AMENDMENT_7.md), on made-up rows only."""

import numpy as np
import pandas as pd

from shiftguard import m2ad


def test_row_reads_view_light_and_per_image_label():
    e = {
        "img_path": "Bird/NG/hole_1_004/A030_I07.png",
        "view": "30",
        "illumination": "7",
        "object_anomaly": 1,
        "image_anomaly": 0,
        "cls_name": "Bird",
        "_list": "test",
    }
    r = m2ad._row(e)
    assert r["view"] == "A030" and r["illumination"] == "I07"
    assert r["label"] == 0 and r["object_anomaly"] == 1
    assert r["scene"] == "Bird/hole_1_004"


def test_worlds_split_by_dataset_order(tmp_path, monkeypatch):
    views = [f"A{a:03d}" for a in range(0, 360, 30)]
    lights = [f"I{i:02d}" for i in range(1, 11)]
    rows = [
        {
            "id": f"Bird/Good/001/{v}_{li}",
            "category": "Bird",
            "label": 0,
            "view": v,
            "illumination": li,
            "scene": "Bird/001",
        }
        for v in views
        for li in lights
    ]
    p = {
        "external": {
            "m2ad": {"dir": str(tmp_path / "m2ad")},
            "m2ad_view": {"dir": str(tmp_path / "m2ad_view")},
            "m2ad_light": {"dir": str(tmp_path / "m2ad_light")},
        }
    }
    monkeypatch.setattr(m2ad, "path", lambda *a: tmp_path.joinpath(*[str(x) for x in a]))
    d = m2ad.out_dir(p)
    pd.DataFrame(rows).to_csv(d / "manifest.csv", index=False)
    np.savez_compressed(d / "dinov2_vits14.npz", features=np.zeros((len(rows), 4), np.float32))
    mapping = m2ad.worlds(p)
    assert mapping["m2ad_view"]["before"] == views[:6]
    assert mapping["m2ad_light"]["before"] == lights[:5]
    w = pd.read_csv(tmp_path / "m2ad_view" / "manifest.csv")
    assert (w.condition == "ref").sum() == 60 and (w.condition == "shift").sum() == 60
