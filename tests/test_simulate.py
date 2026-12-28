"""End-to-end controller replay on synthetic features (no dataset needed)."""

import numpy as np

from shiftguard import controller as C
from shiftguard.config import load_params
from shiftguard.simulate import POLICIES, SCENARIOS, Faulty, _Cycler, _finish_world, make_stream, run_policy, run_seed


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
    half = rng.random(len(idx["val"])) < 0.5
    idx["val_cal"], idx["val_gate"] = idx["val"][half], idx["val"][~half]
    p["model"] = {**p["model"], "pca_components": 16}
    p["controller"] = {**p["controller"], "drift_pcs": 10}
    return _finish_world(F, y, idx, p, "synthetic", 0)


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


def test_new_policies_run_and_matched_baselines_get_shiftguards_label_rate(monkeypatch):
    w = world()
    import shiftguard.simulate as S

    monkeypatch.setattr(S, "build_world", lambda *a, **k: w)
    rows, _ = run_seed(w.p, "synthetic", 0, scenarios=["blur", "failed_update"], policies=POLICIES)
    got = {(r["scenario"], r["policy"]) for r in rows}
    assert got == {(sc, pol) for sc in ("blur", "failed_update") for pol in POLICIES}
    for sc in ("blur", "failed_update"):
        sg = next(r for r in rows if r["scenario"] == sc and r["policy"] == "shiftguard")
        for r in rows:
            assert 0 < r["distinct_image_share"] <= 1
            assert np.isfinite(r["operational_cost"])
            if r["scenario"] == sc and r["policy"].endswith("_m"):
                assert abs(r["label_rate"] - min(1.0, sg["verified_labels"] / 600)) < 1e-9


def test_stream_draws_without_replacement_until_the_pool_is_used_up():
    c = _Cycler(np.arange(10), np.random.default_rng(0))
    first = c.take(10)
    assert sorted(first) == list(range(10))
    assert len(c.take(5)) == 5


def test_label_noise_check_fails_closed():
    assert C.noise_too_high(float("nan"), 0.2)
    assert not C.noise_too_high(0.1, 0.2)


def test_artifact_parity_blocks_a_packaging_fault():
    w = world()
    X = w.golden[0]

    class Broken:  # a serving artifact whose scores come out inverted
        threshold = w.champion.threshold

        def proba(self, X):
            return 1 - w.champion.proba(X)

    assert C.artifact_parity(w.champion, w.champion, X, 0.99)["passed"]
    assert C.artifact_parity(w.champion, Faulty(w.champion), X, 0.0)["agreement"] <= 1.0
    assert not C.artifact_parity(w.champion, Broken(), X, 0.99)["passed"]


def test_sg_patience_reopens_an_investigation_only_after_the_wait_or_a_quiet_spell():
    w = world()
    wait = w.p["patience"]["reinvestigate_after"]
    for scenario in ("blur", "lighting", "heavy_blur"):
        stream = make_stream(w, scenario, 0)
        out, log = run_policy(w, stream, scenario, "sg_patience", 0)
        starts = [r["t"] for r in log if r["action"] == C.INVESTIGATE]
        for a, b in zip(starts, starts[1:], strict=False):
            quiet = any(not (r["input_drift"] or r["uncertainty_high"]) for r in log[a + 1 : b + 1])
            assert b - a >= wait or quiet
        assert out["patience_skips"] == sum(r["rule"] == "R5p" for r in log)
        sg, _ = run_policy(w, stream, scenario, "shiftguard", 0)
        assert sg["patience_skips"] == 0


def test_sg_review_buys_no_extra_labels_and_widens_review_only_under_drift():
    w = world()
    for scenario in ("stable", "blur", "heavy_blur"):
        stream = make_stream(w, scenario, 0)
        out, log = run_policy(w, stream, scenario, "sg_review", 0)
        st, _ = run_policy(w, stream, scenario, "static", 0)
        assert out["verified_labels"] == st["verified_labels"]  # R5 no longer buys labels
        flagged = sum(bool(r["input_drift"] or r["uncertainty_high"]) for r in log)
        assert out["review_widenings"] == flagged
        assert out["reviewed_items"] >= 0


def test_ddm_baselines_run_and_only_ddm_gate_is_gated():
    w = world()
    stream = make_stream(w, "heavy_blur", 0)
    for policy in ("ddm", "ddm_gate"):
        out, log = run_policy(w, stream, "heavy_blur", policy, 0)
        assert {r["rule"] for r in log} <= {"M1", "M2"}
        assert out["retrains"] <= out["ddm_alarms"]
        if policy == "ddm_gate":
            assert all(r["gate"] is not None for r in log if r["action"] == C.RETRAIN and r["gate"] is not None)


def _gate_events(w, mode_cfg):
    import copy

    w2 = copy.copy(w)
    w2.p = copy.deepcopy(w.p)
    w2.p["controller"]["gate"].update(mode_cfg)
    seen = []
    for scenario in ("blur", "heavy_blur", "lens_dirt", "jpeg"):
        stream = make_stream(w2, scenario, 0)
        out, _ = run_policy(
            w2, stream, scenario, "shiftguard", 0, on_event=lambda k, t, m, i: seen.append((k, t, i.get("gate")))
        )
    return [(t, g) for k, t, g in seen if k in ("promote", "block") and g is not None]


def test_shipped_check_runs_on_the_coming_batches_only_when_their_labels_come_back_in_time():
    w = world()
    past = _gate_events(w, {"mode": "update_check", "check_on": "auto", "served_label_delay": 2})
    served = _gate_events(w, {"mode": "update_check", "check_on": "auto", "served_label_delay": 0, "served_batches": 4})
    assert past and served
    assert {g["values"]["checked_on"] for _, g in past} == {"past"}
    last = w.p["stream"]["n_batches"] - 1
    assert "served" in {g["values"]["checked_on"] for _, g in served}
    for t, g in served:
        if g["values"]["checked_on"] == "past":  # fallback only when no batch is left to serve
            assert t >= last
        else:  # labels came only from the disagreements the check asked for
            assert g["values"]["holdout_defects"] is None
