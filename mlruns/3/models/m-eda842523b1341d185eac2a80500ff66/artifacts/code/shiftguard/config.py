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
        return yaml.safe_load(f)


def path(*parts: str) -> Path:
    out = ROOT.joinpath(*parts)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


# keep runs offline and reproducible: no telemetry calls from MLflow
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")
