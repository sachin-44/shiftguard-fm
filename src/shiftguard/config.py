"""Load params.yaml and resolve paths relative to the repository root."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(os.environ.get("SHIFTGUARD_ROOT", Path(__file__).resolve().parents[2]))


def load_params(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path) if path else ROOT / "params.yaml"
    with open(p) as f:
        params = yaml.safe_load(f)
    # Amendment 4: SHIFTGUARD_DATASET=ksdd2 points every stage at the KolektorSDD2 copies of the
    # processed data and features; nothing else in the parameters changes
    ds = os.environ.get("SHIFTGUARD_DATASET", "visa")
    if ds != "visa":
        alt = params[ds]
        params["data"] = {**params["data"], "processed_dir": alt["processed_dir"], "categories": alt["categories"]}
        params["features"] = {**params["features"], "dir": alt["features_dir"]}
        params["dataset"] = ds
    return params


def path(*parts: str) -> Path:
    out = ROOT.joinpath(*parts)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


# keep runs offline and reproducible: no telemetry calls from MLflow
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")
