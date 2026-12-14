"""Fixed, seeded image shifts that simulate changes on the production line.

Shifts are applied to already-split images, so no shifted copy of a training image can
leak into evaluation. Every transform is deterministic given (image id, variant).
"""

from __future__ import annotations

import hashlib
import io

import numpy as np
from PIL import Image
from scipy.ndimage import affine_transform, gaussian_filter

VARIANTS = (
    "clean",
    "lighting",
    "blur",
    "noise",
    "lighting_blur",
    "heavy_blur",
    # three NEW shift families, pre-registered for the confirmatory run (docs/PREREGISTRATION.md)
    "camera_shift",
    "jpeg",
    "lens_dirt",
)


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


def camera_shift(img: np.ndarray, max_angle: float, max_shift: float, rng: np.random.Generator) -> np.ndarray:
    """The camera mount was bumped: each part is seen slightly rotated and off-centre
    (random angle in [-max_angle, max_angle] degrees, offset up to max_shift pixels)."""
    a = np.deg2rad(rng.uniform(-max_angle, max_angle))
    dy, dx = rng.uniform(-max_shift, max_shift, 2)
    c, s = np.cos(a), np.sin(a)
    rot = np.array([[c, -s], [s, c]])
    centre = (np.array(img.shape[:2]) - 1) / 2.0
    offset = centre - rot @ centre - np.array([dy, dx])
    out = np.stack(
        [
            affine_transform(img[..., k].astype(np.float32), rot, offset=offset, order=1, mode="reflect")
            for k in range(3)
        ],
        axis=-1,
    )
    return np.clip(out, 0, 255).astype(np.uint8)


def jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    """Heavy JPEG compression, as after a camera firmware or bandwidth setting change."""
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=quality)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


def lens_dirt(img: np.ndarray, n_spots: int, radius: tuple, opacity: float) -> np.ndarray:
    """Dust or oil on the lens: the SAME dark, soft spots on every image (the spot layout is
    seeded by the variant name only, because the dirt sits on the lens, not on the part)."""
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(b"lens_dirt").digest()[:8], "little"))
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    mask = np.zeros((h, w), np.float32)
    for _ in range(n_spots):
        cy, cx = rng.uniform(0, h), rng.uniform(0, w)
        r = rng.uniform(*radius)
        mask = np.maximum(mask, np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r**2)))
    x = img.astype(np.float32) * (1.0 - opacity * mask[..., None])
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
    if variant == "camera_shift":
        return camera_shift(
            img, cfg["camera_shift"]["max_angle"], cfg["camera_shift"]["max_shift"], _rng(image_id, variant)
        )
    if variant == "jpeg":
        return jpeg(img, **cfg["jpeg"])
    if variant == "lens_dirt":
        c = cfg["lens_dirt"]
        return lens_dirt(img, c["n_spots"], tuple(c["radius"]), c["opacity"])
    raise ValueError(f"unknown variant {variant!r}")
