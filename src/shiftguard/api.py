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
from typing import Literal

import joblib
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel, Field

from . import __version__
from . import controller as C
from . import update_check as UC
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


class PricesIn(BaseModel):
    miss: float = Field(10.0, ge=0, description="price of a missed defect, in false alarms")
    false_alarm: float = Field(1.0, ge=0)
    label: float = Field(0.1, ge=0, description="price of one verified label, in false alarms")
    harmful_update: float = Field(25.0, ge=0)


MAX_ITEMS = 200_000


class UpdateCheckIn(BaseModel):
    champion_says: list[bool] = Field(..., max_length=MAX_ITEMS, description="deployed model, True = defect")
    candidate_says: list[bool] = Field(..., max_length=MAX_ITEMS)
    labels: dict[int, bool] = Field(default_factory=dict, description="true labels gathered so far, by item")
    items_per_period: int = Field(..., ge=1)
    periods_left: int = Field(..., ge=1)
    decisions: int = Field(1, ge=1, description="checks sharing the error budget over the deployment")
    method: Literal["auto", "exact", "discern"] = "exact"
    seed: int = 0
    prices: PricesIn = Field(default_factory=PricesIn)


def _model():
    m = STATE["model"]
    if m is None:
        raise HTTPException(503, "no model loaded")
    return m


def _features(batch: FeatureBatch, n_features: int) -> np.ndarray:
    X = np.asarray(batch.features, dtype=np.float32)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] != n_features:
        raise HTTPException(422, f"expected one or more rows of {n_features} features")
    if not np.all(np.isfinite(X)):
        raise HTTPException(422, "features must be finite numbers")
    return X


@app.get("/health")
def health() -> dict:
    return {"status": "ok" if STATE["model"] is not None else "no-model", "version": __version__}


@app.get("/model")
def model_info() -> dict:
    m = _model()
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
    m = _model()
    X = featurize(np.asarray(img, dtype=np.uint8))
    p = m.proba(X)
    return {
        "p_defect": float(p[0]),
        "decision": str(m.decide(p)[0]),
        "model_version": m.version,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


@app.post("/predict/features")
def predict_features(batch: FeatureBatch) -> dict:
    m = _model()
    X = _features(batch, m.n_features)
    p = m.proba(X)
    return {"p_defect": p.tolist(), "decision": m.decide(p).tolist(), "model_version": m.version}


@app.post("/monitor/drift")
def drift(batch: FeatureBatch) -> dict:
    if STATE["monitor"] is None:
        raise HTTPException(503, "no drift monitor exported; run the registry stage")
    r = STATE["monitor"].check(_features(batch, _model().n_features))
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


@app.post("/update/check")
def update_check(req: UpdateCheckIn) -> dict:
    """Should a retrained candidate replace the deployed model? Send both models' decisions on the new
    period's unlabelled items and the labels gathered so far; the answer is deploy, keep, or label with
    the next items to label (see shiftguard.update_check)."""
    try:
        v = UC.check(
            req.champion_says,
            req.candidate_says,
            req.labels,
            prices=UC.Prices(**req.prices.model_dump()),
            items_per_period=req.items_per_period,
            periods_left=req.periods_left,
            decisions=req.decisions,
            method=req.method,
            seed=req.seed,
        )
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    return v.to_dict()
