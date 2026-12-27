import io
import json

import joblib
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from shiftguard import controller as C
from shiftguard.drift import DriftMonitor


def client(tmp_path, monkeypatch, model):
    joblib.dump(model, tmp_path / "m.joblib")
    joblib.dump(
        DriftMonitor(5).fit(np.random.default_rng(0).normal(size=(200, model.n_features))),
        tmp_path / "d.joblib",
    )
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "m.joblib"))
    monkeypatch.setenv("MONITOR_PATH", str(tmp_path / "d.joblib"))
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    from shiftguard import api

    return TestClient(api.app)


def test_endpoints(tmp_path, monkeypatch, trained):
    model, _, (Xv, _) = trained
    with client(tmp_path, monkeypatch, model) as c:
        assert c.get("/health").json()["status"] == "ok"
        assert c.get("/model").json()["version"] == "v1"
        r = c.post("/predict/features", json={"features": Xv[:5].tolist()}).json()
        assert len(r["p_defect"]) == 5 and set(r["decision"]) <= {"normal", "defect", "review"}
        assert c.post("/predict/features", json={"features": [[1.0, 2.0]]}).status_code == 422
        assert "drift" in c.post("/monitor/drift", json={"features": Xv[:50].tolist()}).json()
        assert len(c.get("/controller/table").json()) == len(C.DECISION_TABLE)
        assert c.post("/controller/decide", json={"input_drift": True}).json()["action"] == "investigate"
        r2 = {"perf_degraded": True, "label_noise_high": True}
        assert c.post("/controller/decide", json=r2).json() == {"rule": "R2", "action": C.ALERT_LABELS}


def test_predict_image_with_handcrafted_model(tmp_path, monkeypatch, trained):
    from shiftguard.features import handcrafted
    from shiftguard.model import build_deployable, fit_head

    rng = np.random.default_rng(0)
    imgs = (rng.random((40, 224, 224, 3)) * 255).astype(np.uint8)
    y = np.array([0, 1] * 20)
    imgs[y == 1, 100:120, 100:120] = 0  # a dark "defect" patch
    X = handcrafted(imgs, n_jobs=1)
    m = build_deployable(fit_head(X, y, 8, 1.0, 0), X, y, "handcrafted", 0.1)
    with client(tmp_path, monkeypatch, m) as c:
        buf = io.BytesIO()
        Image.fromarray(imgs[1]).save(buf, format="PNG")
        r = c.post("/predict", files={"file": ("x.png", buf.getvalue())}).json()
        assert r["decision"] in {"normal", "defect", "review"} and 0 <= r["p_defect"] <= 1


def test_update_check_endpoint(tmp_path, monkeypatch, trained):
    model, _, _ = trained
    rng = np.random.default_rng(0)
    y = rng.random(3000) < 0.1
    champ = np.where(rng.random(3000) < 0.12, ~y, y)
    cand = champ.copy()
    fix = np.flatnonzero((champ != y) & (rng.random(3000) < 0.6))
    cand[fix] = y[fix]
    body = {
        "champion_says": champ.tolist(),
        "candidate_says": cand.tolist(),
        "items_per_period": 3000,
        "periods_left": 5,
        "method": "exact",
    }
    with client(tmp_path, monkeypatch, model) as c:
        labels: dict = {}
        for _ in range(20):
            r = c.post("/update/check", json={**body, "labels": labels})
            assert r.status_code == 200
            v = r.json()
            if v["action"] != "label":
                break
            labels.update({str(i): bool(y[i]) for i in v["next_to_label"]})
        assert v["action"] == "deploy" and v["saving_lo"] > 0
        assert c.post("/update/check", json={**body, "candidate_says": [True]}).status_code == 422
        assert c.post("/update/check", json={**body, "labels": {"99999": True}}).status_code == 422
        assert c.post("/update/check", json={**body, "method": "vote"}).status_code == 422
        assert c.post("/update/check", json={**body, "prices": {"label": -1}}).status_code == 422
        auto = c.post("/update/check", json={**body, "method": "auto", "prices": {"label": 3}}).json()
        assert auto["method"] == "exact"


def test_bad_features_and_missing_model(tmp_path, monkeypatch, trained):
    model, _, (Xv, _) = trained
    with client(tmp_path, monkeypatch, model) as c:
        bad = Xv[:2].tolist()
        bad[0][0] = float("nan")
        assert c.post("/predict/features", content=json.dumps({"features": bad})).status_code == 422
        assert c.post("/predict/features", json={"features": []}).status_code == 422
        assert c.post("/monitor/drift", json={"features": [[1.0, 2.0]]}).status_code == 422
        from shiftguard import api

        monkeypatch.setitem(api.STATE, "model", None)
        assert c.get("/health").json()["status"] == "no-model"
        assert c.post("/predict/features", json={"features": Xv[:2].tolist()}).status_code == 503
        assert c.get("/model").status_code == 503
