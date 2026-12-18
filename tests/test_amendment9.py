"""Amendment 9: learning from reviews, the cost estimate and the cost gate (synthetic features)."""

import numpy as np
from test_simulate import world

from shiftguard import controller as C
from shiftguard import simulate as S
from shiftguard.config import load_params


def test_cost_per_item_counts_reviews_and_wrong_automatic_decisions():
    w = world()
    m = S.copy.copy(w.champion)
    m.review_cost_ratio = 0.1
    costs = load_params()["costs"]
    X, y = w.golden
    d = m.decide(m.proba(X))
    wrong = ((d != "review") & ((d == "defect") != y.astype(bool))).mean()
    expect = costs["reviewed_item"] * (d == "review").mean() + costs["decision_error"] * wrong
    assert np.isclose(C.cost_per_item(m, X, X, y, costs), expect)


def test_cost_gate_blocks_a_candidate_that_costs_more():
    w = world()
    a = S.copy.copy(w.champion)
    a.review_cost_ratio = 0.1
    worse = S.copy.copy(a)
    worse.threshold = 0.999  # decides almost everything normal: misses every defect it does not review
    cfg = dict(w.p["controller"]["gate"])
    X, y = w.golden
    g = C.cost_gate(a, worse, w.golden, (X, y), X, 0.0, cfg, load_params()["costs"], 0.0)
    assert g["values"]["cost_candidate"] >= g["values"]["cost_champion"] or not g["checks"]["cost_ok"]


def test_learning_policy_gets_review_labels_and_earlier_policies_do_not():
    w = world()
    w.p["amendment9"] = load_params()["amendment9"]
    stream = S.make_stream(w, "blur", 0)
    out, _ = S.run_policy(w, stream, "blur", "sg_learn", 0)
    assert out["policy"] == "sg_learn" and out["review_labels"] > 0
    ref, _ = S.run_policy(w, stream, "blur", "sg_chow", 0)
    assert "review_labels" not in ref
    # learning from reviews buys nothing: the verified labels are the same random ones
    assert out["verified_labels"] == ref["verified_labels"]
