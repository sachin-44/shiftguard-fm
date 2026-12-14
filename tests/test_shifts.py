import numpy as np

from shiftguard import shifts

CFG = {
    "lighting": {"gain": 0.8, "contrast": 0.9, "warm_cast": 0.0},
    "blur": {"sigma": 1.0},
    "heavy_blur": {"sigma": 2.5},
    "noise": {"sigma": 12.0},
    "camera_shift": {"max_angle": 10.0, "max_shift": 12.0},
    "jpeg": {"quality": 10},
    "lens_dirt": {"n_spots": 8, "radius": [6.0, 16.0], "opacity": 0.7},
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


def test_new_families_behave_as_described():
    smooth = np.tile(np.linspace(40, 220, 64, dtype=np.float32)[None, :, None], (64, 1, 3)).astype(np.uint8)
    a = shifts.apply(smooth, "camera_shift", "img-1", CFG)
    assert not np.array_equal(a, smooth)
    assert not np.array_equal(a, shifts.apply(smooth, "camera_shift", "img-2", CFG))  # per-part pose
    assert np.array_equal(a, shifts.apply(smooth, "camera_shift", "img-1", CFG))  # deterministic
    j = shifts.apply(IMG, "jpeg", "a", CFG)
    assert np.abs(j.astype(int) - IMG).mean() > 5  # quality 10 is lossy
    d1 = shifts.apply(smooth, "lens_dirt", "img-1", CFG)
    d2 = shifts.apply(smooth, "lens_dirt", "img-2", CFG)
    assert d1.mean() < smooth.mean() and np.array_equal(d1, d2)  # same spots on every image


def test_params_and_code_list_the_same_variants():
    from shiftguard.config import load_params

    assert tuple(load_params()["shifts"]["variants"]) == shifts.VARIANTS
