"""Amendment 8: the cost-aware review rule and the slow and partial changes (synthetic features)."""

import numpy as np
from test_simulate import world

from shiftguard import simulate as S
from shiftguard.config import load_params


def test_constants_match_params():
    a8 = load_params()["amendment8"]
    assert S.GRADUAL_BATCHES == a8["gradual_batches"]
    assert S.PARTIAL_SHARE == a8["partial_share"]


def test_cost_aware_rule_reviews_items_whose_error_probability_exceeds_the_cost_ratio():
    w = world()
    m = S.copy.copy(w.champion)
    p = np.array([0.02, 0.08, 0.15, 0.5, 0.85, 0.95, 0.99])
    plain = m.decide(p)
    m.review_cost_ratio = 0.1
    chow = m.decide(p)
    err = np.where(p >= m.threshold, 1 - p, p)
    assert np.all((chow == "review") == ((plain == "review") | (err > 0.1)))
    assert not hasattr(w.champion, "review_cost_ratio")  # the shared champion is untouched


def test_shares_ramp_and_stay_partial():
    cfg = load_params()["stream"]
    c = cfg["change_at"]
    g = [S.scenario_plan("gradual_blur", t, cfg)["share"] for t in range(cfg["n_batches"])]
    assert g[:c] == [0.0] * c and g[c] == 1 / S.GRADUAL_BATCHES and g[c + S.GRADUAL_BATCHES - 1] == 1.0
    q = [S.scenario_plan("partial_lighting", t, cfg)["share"] for t in range(cfg["n_batches"])]
    assert set(q[c:]) == {S.PARTIAL_SHARE} and set(q[:c]) == {0.0}
    assert S.scenario_plan("blur", c, cfg)["share"] == 0.0  # earlier scenarios are unchanged


def test_mixed_stream_uses_the_shifted_rows_of_the_same_images():
    w = world()
    n = len(w.y)
    stream = S.make_stream(w, "partial_blur", 0)
    post = np.concatenate([b["items"] for b in stream[w.p["stream"]["change_at"] :]])
    shifted = post >= n
    assert 0.15 < shifted.mean() < 0.45
    assert np.array_equal(w.F["cat_blur"][post[shifted]], w.F["blur"][post[shifted] - n])
    for b in stream:
        assert np.array_equal(b["y_true"], w.y[b["items"] % n])
    out, _ = S.run_policy(w, stream, "partial_blur", "sg_chow", 0)
    assert out["policy"] == "sg_chow" and out["reviewed_items"] > 0


def test_earlier_scenarios_draw_the_same_stream():
    w1, w2 = world(), world()
    for sc in ("blur", "contaminated"):
        a, b = S.make_stream(w1, sc, 3), S.make_stream(w2, sc, 3)
        assert all(np.array_equal(x["items"], y["items"]) for x, y in zip(a, b, strict=True))
        assert all(x["variant"] in ("clean", "blur") for x in a)
