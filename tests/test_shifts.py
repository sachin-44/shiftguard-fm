import numpy as np

from shiftguard import shifts

CFG = {
    "lighting": {"gain": 0.8, "contrast": 0.9, "warm_cast": 0.0},
    "blur": {"sigma": 1.0},
    "heavy_blur": {"sigma": 2.5},
    "noise": {"sigma": 12.0},
}
IMG = (np.random.default_rng(0).random((64, 64, 3)) * 255).astype(np.uint8)


def test_clean_is_identity():
    assert np.array_equal(shifts.apply(IMG, "clean", "a", CFG), IMG)


def test_shifts_are_deterministic_per_image():
    a = shifts.apply(IMG, "noise", "img-1", CFG)
    b = shifts.apply(IMG, "noise", "img-1", CFG)
    c = shifts.apply(IMG, "noise", "img-2", CFG)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_lighting_darkens_and_blur_smooths():
    assert shifts.apply(IMG, "lighting", "a", CFG).mean() < IMG.mean()
    grad = lambda x: np.abs(np.diff(x.astype(float), axis=0)).mean()  # noqa: E731
    assert grad(shifts.apply(IMG, "blur", "a", CFG)) < grad(IMG)


def test_all_variants_keep_shape_and_dtype():
    for v in shifts.VARIANTS:
        out = shifts.apply(IMG, v, "a", CFG)
        assert out.shape == IMG.shape and out.dtype == np.uint8
