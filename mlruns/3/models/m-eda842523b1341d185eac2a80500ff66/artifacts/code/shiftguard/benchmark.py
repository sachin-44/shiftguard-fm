"""Inference latency on this machine (CPU), per image, batch size 1.

DINOv2 compute does not depend on the weight values, so when the pretrained weights cannot
be downloaded the benchmark uses the same architecture with random weights and says so.
Writes results/latency.json (or $LATENCY_OUT). Without a trained champion (CI runner) the
head is skipped and only the feature extractors are timed.
"""

from __future__ import annotations

import json
import os
import platform
import time

import joblib
import numpy as np

from .config import path
from .features import embed, handcrafted_one


def timeit(fn, n=30, warm=3) -> float:
    for _ in range(warm):
        fn()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t) / n * 1000


def cpu_name() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def main() -> None:
    rng = np.random.default_rng(0)
    img = (rng.random((224, 224, 3)) * 255).astype(np.uint8)
    champ = path("models", "champion.joblib")
    model = joblib.load(champ) if champ.exists() else None  # CI runners have no trained model
    out = {
        "cpu": cpu_name(),
        "cpu_count": os.cpu_count(),
        "champion_backbone": model.backbone if model is not None else None,
        "handcrafted_features_ms": timeit(lambda: handcrafted_one(img)),
    }
    net = None
    try:
        import torch

        torch.set_num_threads(os.cpu_count())
        repo = os.environ.get("DINOV2_REPO", "facebookresearch/dinov2")
        src = "local" if os.path.isdir(repo) else "github"
        try:
            net = torch.hub.load(repo, "dinov2_vits14", source=src, pretrained=True).eval()
            out["dinov2_weights"] = "pretrained"
        except Exception:  # noqa: BLE001 (weights host unreachable: same compute, random weights)
            net = torch.hub.load(repo, "dinov2_vits14", source=src, pretrained=False).eval()
            out["dinov2_weights"] = "random (latency only; pretrained weights were not reachable)"
        out["dinov2_vits14_ms"] = timeit(lambda: embed(net, "dinov2_vits14", img[None], batch_size=1), n=20)
        out["dinov2_params_millions"] = sum(p.numel() for p in net.parameters()) / 1e6
    except ImportError:
        out["dinov2_vits14_ms"] = None
    if model is not None:
        if model.backbone == "dinov2_vits14" and net is not None:
            x = embed(net, "dinov2_vits14", img[None], batch_size=1)
        else:
            x = handcrafted_one(img)[None]
        out["head_and_decision_ms"] = timeit(lambda: model.decide(model.proba(x)))
    target = os.environ.get("LATENCY_OUT", str(path("results", "latency.json")))
    with open(target, "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
