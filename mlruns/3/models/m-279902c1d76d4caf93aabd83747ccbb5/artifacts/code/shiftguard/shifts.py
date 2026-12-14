"""Fixed, seeded image shifts that simulate changes on the production line.

Shifts are applied to already-split images, so no shifted copy of a training image can
leak into evaluation. Every transform is deterministic given (image id, variant).
"""

from __future__ import annotations

import hashlib

import numpy as np
from scipy.ndimage import gaussian_filter

VARIANTS = ("clean", "lighting", "blur", "noise", "lighting_blur", "heavy_blur")


def _rng(image_id: str, variant: str) -> np.random.Generator:
    h = hashlib.sha256(f"{image_id}|{variant}".encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def lighting(img: np.ndarray, gain: float, contrast: float, warm_cast: float) -> np.ndarray:
    """Dimmer, flatter, warmer light, as after a lamp or exposure change."""
    x = img.astype(np.float32)
    mean = x.mean(axis=(0, 1), keepdims=True)
    x = (x - mean) * contrast + mean
    x = x * gain
    x[..., 0] *= 1.0 + warm_cast
    x[..., 2] *= 1.0 - warm_cast
    return np.clip(x, 0, 255).astype(np.uint8)


def blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Defocus blur, as after the camera is knocked out of focus."""
    x = gaussian_filter(img.astype(np.float32), sigma=(sigma, sigma, 0))
    return np.clip(x, 0, 255).astype(np.uint8)


def noise(img: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Sensor noise, as with higher gain in low light."""
    x = img.astype(np.float32) + rng.normal(0.0, sigma, img.shape)
    return np.clip(x, 0, 255).astype(np.uint8)


def apply(img: np.ndarray, variant: str, image_id: str, cfg: dict) -> np.ndarray:
    if variant == "clean":
        return img
    if variant == "lighting":
        return lighting(img, **cfg["lighting"])
    if variant == "blur":
        return blur(img, **cfg["blur"])
    if variant == "noise":
        return noise(img, cfg["noise"]["sigma"], _rng(image_id, variant))
    if variant == "heavy_blur":
        return blur(img, **cfg["heavy_blur"])
    if variant == "lighting_blur":
        return blur(lighting(img, **cfg["lighting"]), **cfg["blur"])
    raise ValueError(f"unknown variant {variant!r}")
