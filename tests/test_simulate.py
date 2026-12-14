"""End-to-end controller replay on synthetic features (no dataset needed)."""

import numpy as np

from shiftguard.config import load_params
from shiftguard.drift import DriftMonitor
from shiftguard.model import build_deployable, fit_head
from shiftguard.simulate import SCENARIOS, World, make_stream, run_policy


def world():
    p = load_params()
    rng = np.random.default_rng(0)
    n, d = 1500, 30
    y = (rng.random(n) < 0.12).astype(int)
    base = rng.normal(0, 1, (n, d)) + y[:, None] * 1.0
    F = {"clean": base, "lighting": base + 0.3, "blur": base * 0.5 + rng.normal(0, 1, (n, d)) * 0.8 + 0.6}
    F["heavy_blur"] = base * 0.3 + rng.normal(0, 1, (n, d)) * 1.2 + 0.9
    split = rng.choice(["train", "val", "test", "stream"], n, p=[0.4, 0.15, 0.15, 0.3])
    idx = {s: np.nonzero(split == s)[0] for s in ("train", "val", "test", "stream")}
    head = fit_head(F["clean"][idx["train"]], y[idx["train"]], 16, 1.0, 0)
    champ = build_deployable(head, F["clean"][idx["val"]], y[idx["val"]], "synthetic", 0.1, "v1")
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
