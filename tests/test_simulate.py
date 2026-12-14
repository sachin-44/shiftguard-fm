"""End-to-end controller replay on synthetic features (no dataset needed)."""

import numpy as np

from shiftguard.config import load_params
from shiftguard.drift import DriftMonitor
from shiftguard.model import calibrated_deployable
from shiftguard.simulate import SCENARIOS, World, make_stream, run_policy


def world():
    p = load_params()
    rng = np.random.default_rng(0)
    n, d = 1500, 30
    y = (rng.random(n) < 0.12).astype(int)
    base = rng.normal(0, 1, (n, d)) + y[:, None] * 1.0
    F = {"clean": base, "lighting": base + 0.3, "blur": base * 0.5 + rng.normal(0, 1, (n, d)) * 0.8 + 0.6}
    F["heavy_blur"] = base * 0.3 + rng.normal(0, 1, (n, d)) * 1.2 + 0.9
    F["camera_shift"] = base * 0.8 + rng.normal(0, 1, (n, d)) * 0.5
    F["jpeg"] = base + rng.normal(0, 1, (n, d)) * 0.4 - 0.3
    F["lens_dirt"] = base * 0.9 - 0.5
    split = rng.choice(["train", "val", "test", "stream"], n, p=[0.4, 0.15, 0.15, 0.3])
    idx = {s: np.nonzero(split == s)[0] for s in ("train", "val", "test", "stream")}
    mcfg = {**p["model"], "pca_components": 16}
    champ = calibrated_deployable(
        F["clean"][idx["train"]], y[idx["train"]], F["clean"][idx["val"]], y[idx["val"]], "synthetic", mcfg, 0, "v1"
    )
    mon = DriftMonitor(10, 0.05, 0.5, 0).fit(F["clean"][idx["train"]])
    return World(F, y, idx, champ, mon, p)


def test_every_scenario_and_policy_runs():
    w = world()
    for scenario in SCENARIOS:
        stream = make_stream(w, scenario, 0)
        for policy in ("static", "drift_only", "shiftguard"):
            out, log = run_policy(w, stream, scenario, policy, 0)
            assert len(log) == w.p["stream"]["n_batches"]
            assert 0 <= out["review_coverage"] <= 1
            if policy == "static":
                assert out["retrains"] == out["promotions"] == 0


def test_streams_are_identical_across_policies():
    w = world()
    a, b = make_stream(w, "blur", 1), make_stream(w, "blur", 1)
    assert all(np.array_equal(x["items"], y["items"]) for x, y in zip(a, b, strict=True))


def test_every_deployed_model_is_calibrated_and_labels_are_counted():
    w = world()
    stream = make_stream(w, "blur", 0)
    seen = []
    out, _ = run_policy(w, stream, "blur", "drift_only", 0, on_event=lambda k, t, m, i: seen.append(m))
    assert w.champion.calibrated
    assert seen and all(m.calibrated for m in seen)
    assert out["verified_labels"] > 0
    st, _ = run_policy(w, stream, "blur", "static", 0)
    sg, _ = run_policy(w, stream, "blur", "shiftguard", 0)
    # INVESTIGATE buys extra verified labels; the cost is counted, never hidden
    assert sg["verified_labels"] >= st["verified_labels"]
