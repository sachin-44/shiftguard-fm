"""Stage `features`: one feature matrix per (backbone, image variant).

Backbones
  handcrafted    colour histogram + LBP + HOG + intensity stats (scikit-image, CPU, no weights)
  resnet18       torchvision ImageNet ResNet-18, global-pooled 512-d (needs torch + weights)
  dinov2_vits14  Meta DINOv2 ViT-S/14, [CLS ; mean patch] 768-d (needs torch + weights)
  clip_vitb16    OpenAI CLIP ViT-B/16 image embedding, 512-d (open_clip; Amendment 2's second
                 foundation-model backbone, a different pre-training objective from DINOv2)
  siglip_vitb16  Google SigLIP ViT-B/16 (WebLI, sigmoid image-text loss), 768-d image embedding
                 (open_clip `ViT-B-16-SigLIP`, weights `webli`; Amendment 3's third backbone)

The foundation backbones are frozen; nothing is fine-tuned. The DINOv2 / ResNet18 files used
for the results are made by the extract-features GitHub Actions workflow and fetched by the
`fetch_features` DVC stage (checksummed release); notebooks/colab_reproduction.ipynb re-checks
them on Colab. This stage computes the cheap handcrafted features locally.

Output: data/features/<backbone>.npz with one array per variant, rows aligned to manifest.csv.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog, local_binary_pattern
from skimage.transform import resize

from . import shifts
from .config import load_params, path

# ---------------------------------------------------------------- handcrafted (E1)


def handcrafted_one(img: np.ndarray) -> np.ndarray:
    hsv = rgb2hsv(img)
    color = np.concatenate([np.histogram(hsv[..., c], bins=16, range=(0, 1), density=True)[0] for c in range(3)])
    gray = rgb2gray(img)
    g8 = (gray * 255).astype(np.uint8)
    lbp1 = local_binary_pattern(g8, 8, 1, "uniform")
    lbp3 = local_binary_pattern(g8, 24, 3, "uniform")
    tex = np.concatenate(
        [
            np.histogram(lbp1, bins=10, range=(0, 10), density=True)[0],
            np.histogram(lbp3, bins=26, range=(0, 26), density=True)[0],
        ]
    )
    small = resize(gray, (128, 128), anti_aliasing=True)
    shape = hog(small, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))
    gy, gx = np.gradient(gray)
    stats = np.array([gray.mean(), gray.std(), np.abs(gx).mean(), np.abs(gy).mean()])
    return np.concatenate([color, tex, shape, stats]).astype(np.float32)


def handcrafted(images: np.ndarray, n_jobs: int = -1) -> np.ndarray:
    return np.stack(Parallel(n_jobs=n_jobs, batch_size=32)(delayed(handcrafted_one)(im) for im in images))


# ---------------------------------------------------------------- foundation models (E2-E4)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def dinov2_pins() -> tuple[str, str | None]:
    """The DINOv2 code revision and weight checksum pinned in params.yaml (features:)."""
    from .config import load_params

    f = load_params()["features"]
    return os.environ.get("DINOV2_REF") or f.get("dinov2_ref", "main"), f.get("dinov2_weights_sha256")


def _load_dinov2(torch, pretrained: bool):
    """DINOv2-S/14 at the pinned facebookresearch/dinov2 commit. Uses the torch.hub cache when
    it is there (the Docker image fills it at build time) so serving needs no network, and
    checks the weight file against the pinned SHA-256."""
    import hashlib

    ref, want = dinov2_pins()
    local = Path(torch.hub.get_dir()) / f"facebookresearch_dinov2_{ref}"
    if local.is_dir():
        m = torch.hub.load(str(local), "dinov2_vits14", source="local", pretrained=pretrained)
    else:
        # skip_validation: the ref is a pinned commit, so the GitHub API check (rate-limited on
        # shared CI runners) adds nothing; the weights are still checked against their SHA-256.
        m = torch.hub.load(
            f"facebookresearch/dinov2:{ref}",
            "dinov2_vits14",
            pretrained=pretrained,
            trust_repo=True,
            skip_validation=True,
        )
    ckpt = Path(torch.hub.get_dir()) / "checkpoints" / "dinov2_vits14_pretrain.pth"
    if pretrained and want and ckpt.exists():
        got = hashlib.sha256(ckpt.read_bytes()).hexdigest()
        if got != want:
            raise RuntimeError(f"DINOv2 weights checksum {got} does not match the pinned {want}")
    return m


def load_backbone(name: str, pretrained: bool = True, device: str = "cpu"):
    import torch

    if name == "resnet18":
        import torchvision

        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        m = torchvision.models.resnet18(weights=weights)
        m.fc = torch.nn.Identity()
    elif name == "dinov2_vits14":
        m = _load_dinov2(torch, pretrained)
    elif name == "clip_vitb16":
        import open_clip

        m, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai" if pretrained else None)
    elif name == "siglip_vitb16":
        import open_clip

        m, _, _ = open_clip.create_model_and_transforms("ViT-B-16-SigLIP", pretrained="webli" if pretrained else None)
    else:
        raise ValueError(name)
    return m.eval().to(device)


def embed(model, name: str, images: np.ndarray, device: str = "cpu", batch_size: int = 64) -> np.ndarray:
    import torch

    out = []
    with torch.inference_mode():
        for i in range(0, len(images), batch_size):
            x = images[i : i + batch_size].astype(np.float32) / 255.0
            if name == "clip_vitb16":  # images are already 224 x 224, CLIP's input size
                x = (x - CLIP_MEAN) / CLIP_STD
            elif name == "siglip_vitb16":  # 224 x 224 input; SigLIP normalises with mean 0.5, std 0.5
                x = (x - 0.5) / 0.5
            else:
                x = (x - IMAGENET_MEAN) / IMAGENET_STD
            x = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().to(device)
            if name == "dinov2_vits14":
                f = model.forward_features(x)
                z = torch.cat([f["x_norm_clstoken"], f["x_norm_patchtokens"].mean(1)], dim=1)
            elif name in ("clip_vitb16", "siglip_vitb16"):
                z = model.encode_image(x)
            else:
                z = model(x)
            out.append(z.float().cpu().numpy())
    return np.concatenate(out)


# ---------------------------------------------------------------- stage entry point


def shifted_images(images: np.ndarray, ids: list[str], variant: str, cfg: dict) -> np.ndarray:
    return np.stack([shifts.apply(im, variant, i, cfg) for im, i in zip(images, ids, strict=True)])


def extract(backbone: str, images: np.ndarray, ids: list[str], p: dict, device: str = "cpu", variants=None) -> dict:
    feats, timing = {}, {}
    model = None if backbone == "handcrafted" else load_backbone(backbone, device=device)
    for variant in variants or p["shifts"]["variants"]:
        imgs = shifted_images(images, ids, variant, p["shifts"])
        t0 = time.perf_counter()
        feats[variant] = handcrafted(imgs) if model is None else embed(model, backbone, imgs, device)
        timing[variant] = (time.perf_counter() - t0) / len(imgs) * 1000
        print(f"{backbone}/{variant}: {feats[variant].shape} {timing[variant]:.1f} ms/img")
    feats["ms_per_image"] = np.array([np.mean(list(timing.values()))])
    return feats


def main() -> None:
    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="handcrafted")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--variant", default=None, help="extract one shift variant only (parallel jobs)")
    ap.add_argument("--out", default=None, help="output file (default data/features/<backbone>.npz)")
    ap.add_argument(
        "--only-missing",
        action="store_true",
        help="keep the variants already in data/features/<backbone>.npz and extract only the missing ones",
    )
    args = ap.parse_args()
    p = load_params()
    proc = path(p["data"]["processed_dir"], "x").parent
    images = np.load(proc / "images.npy")
    ids = pd.read_csv(proc / "manifest.csv")["id"].tolist()
    out = path(args.out) if args.out else path(p["features"]["dir"], f"{args.backbone}.npz")
    old = dict(np.load(out)) if (args.only_missing and out.exists()) else {}
    todo = [v for v in p["shifts"]["variants"] if v not in old]
    if args.variant:
        todo = [args.variant]
    feats = extract(args.backbone, images, ids, p, args.device, variants=todo)
    if old:
        n_old = len(p["shifts"]["variants"]) - len(todo)
        feats["ms_per_image"] = (old["ms_per_image"] * n_old + feats["ms_per_image"] * len(todo)) / (n_old + len(todo))
    np.savez_compressed(out, **{**old, **feats})


if __name__ == "__main__":
    main()
