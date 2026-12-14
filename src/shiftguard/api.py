"""FastAPI inspection service.

Model source, in order:
  1. MLflow registry alias, if MLFLOW_TRACKING_URI is set:  models:/<MODEL_NAME>@champion
  2. models/champion.joblib (exported by the registry stage)

Run:  uvicorn shiftguard.api:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import io
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel, Field

from . import __version__
from . import controller as C
from .config import ROOT


@asynccontextmanager
async def lifespan(_app):
    _startup()
    yield


app = FastAPI(title="ShiftGuard-FM", version=__version__, lifespan=lifespan)
STATE: dict = {"model": None, "monitor": None, "source": None, "backbone_model": None}


def load_model():
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    name = os.environ.get("MODEL_NAME", "shiftguard-head")
    if uri:
        try:
            import mlflow

            mlflow.set_tracking_uri(uri)
            model = mlflow.pyfunc.load_model(f"models:/{name}@champion").unwrap_python_model().model
            return model, f"mlflow:{name}@champion"
        except Exception as e:  # noqa: BLE001 (fall back to the exported file)
            print(f"MLflow load failed ({e}); falling back to file")
    path = Path(os.environ.get("MODEL_PATH", ROOT / "models" / "champion.joblib"))
    return joblib.load(path), str(path)


def _startup() -> None:
    STATE["model"], STATE["source"] = load_model()
    mon = Path(os.environ.get("MONITOR_PATH", ROOT / "models" / "drift_monitor.joblib"))
    STATE["monitor"] = joblib.load(mon) if mon.exists() else None
    # Load the image backbone now, not inside the first /predict request (the Docker image
    # pre-fetches the DINOv2 weights at build time). SHIFTGUARD_LAZY_BACKBONE=1 skips this.
    if STATE["model"].backbone != "handcrafted" and os.environ.get("SHIFTGUARD_LAZY_BACKBONE") != "1":
        try:
            from .features import load_backbone

            STATE["backbone_model"] = load_backbone(STATE["model"].backbone)
        except Exception as e:  # noqa: BLE001 (feature-vector endpoints still work without torch)
            print(f"backbone not loaded at startup ({e}); /predict will try again on first use")


def featurize(img: np.ndarray) -> np.ndarray:
    """Turn one 224x224 RGB image into the champion's feature space."""
    backbone = STATE["model"].backbone
    if backbone == "handcrafted":
        from .features import handcrafted_one

        return handcrafted_one(img)[None, :]
    from .features import embed, load_backbone

    if STATE["backbone_model"] is None:
        try:
            STATE["backbone_model"] = load_backbone(backbone)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(
                503, f"{backbone} backbone is not available here ({e}); /predict/features still works"
            ) from e
    return embed(STATE["backbone_model"], backbone, img[None])


class FeatureBatch(BaseModel):
    features: list[list[float]] = Field(..., description="rows in the champion's feature space")


class SignalsIn(BaseModel):
    input_drift: bool = False
    uncertainty_high: bool = False
    perf_degraded: bool | None = None
    prevalence_shift: bool = False
    watch_regression: bool = False
    label_noise_high: bool = False
    in_cooldown: bool = False


@app.get("/health")
def health() -> dict:
    return {"status": "ok" if STATE["model"] is not None else "no-model", "version": __version__}


@app.get("/model")
def model_info() -> dict:
    m = STATE["model"]
    return {
        "source": STATE["source"],
        "version": m.version,
        "backbone": m.backbone,
        "threshold": m.threshold,
        "review_margin": m.margin,
        "calibrated": m.calibrated,
        "validation_metrics": m.baseline,
    }


@app.post("/predict")
def predict(file: UploadFile = File(...)) -> dict:  # sync: FastAPI runs it in a worker thread
    try:
        img = Image.open(io.BytesIO(file.file.read())).convert("RGB").resize((224, 224), Image.BICUBIC)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"not an image: {e}") from e
    t0 = time.perf_counter()
    X = featurize(np.asarray(img, dtype=np.uint8))
    m = STATE["model"]
    p = m.proba(X)
    return {
        "p_defect": float(p[0]),
        "decision": str(m.decide(p)[0]),
        "model_version": m.version,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


@app.post("/predict/features")
def predict_features(batch: FeatureBatch) -> dict:
    m = STATE["model"]
    X = np.asarray(batch.features, dtype=np.float32)
    if X.ndim != 2 or X.shape[1] != m.n_features:
        raise HTTPException(422, f"expected rows of {m.n_features} features")
    p = m.proba(X)
    return {"p_defect": p.tolist(), "decision": m.decide(p).tolist(), "model_version": m.version}


@app.post("/monitor/drift")
def drift(batch: FeatureBatch) -> dict:
    if STATE["monitor"] is None:
        raise HTTPException(503, "no drift monitor exported; run the registry stage")
    r = STATE["monitor"].check(np.asarray(batch.features, dtype=np.float32))
    return {"drift": r["drift"], "drift_share": r["drift_share"]}


@app.get("/controller/table")
def table() -> list[dict]:
    return [{"rule": r, "when": w, "meaning": d, "action": a} for r, w, d, a in C.DECISION_TABLE]


@app.post("/controller/decide")
def decide(s: SignalsIn) -> dict:
    sig = C.Signals(
        input_drift=s.input_drift,
        uncertainty_high=s.uncertainty_high,
        perf_degraded=s.perf_degraded,
        prevalence_shift=s.prevalence_shift,
        watch_regression=s.watch_regression,
        label_noise_high=s.label_noise_high,
    )
    rule, action = C.decide(sig, s.in_cooldown)
    return {"rule": rule, "action": action}
