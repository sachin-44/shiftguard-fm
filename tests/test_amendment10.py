"""Amendment 10: the label-free rule, the stricter retrain trigger and the label-free cost estimate."""

import numpy as np
from test_simulate import world

from shiftguard import controller as C
from shiftguard import simulate as S
from shiftguard.config import load_params


def _w():
    w = world()
    p = load_params()
    w.p["amendment9"], w.p["amendment10"] = p["amendment9"], p["amendment10"]
    return w


def test_label_free_rule_decides_like_the_rule_and_buys_no_labels():
    w = _w()
    stream = S.make_stream(w, "blur", 0)
    free, _ = S.run_policy(w, stream, "blur", "static_free", 0)
    rule, _ = S.run_policy(w, stream, "blur", "static_chow", 0)
    assert free["verified_labels"] == 0 and rule["verified_labels"] > 0
    for k in ("decision_errors", "reviewed_items", "retrains"):
        assert free[k] == rule[k]


def test_sg_cost_never_retrains_on_the_accuracy_alarm():
    w = _w()
    stream = S.make_stream(w, "blur", 0)
    _, log = S.run_policy(w, stream, "blur", "sg_cost", 0)
    assert all(e["rule"] != "R3" for e in log)
    assert all(e["rule"] in ("R7", "R1") for e in log if e["action"] in (C.RETRAIN, C.ROLLBACK))


def test_expected_cost_is_review_price_or_probability_of_a_wrong_decision():
    w = _w()
    m = S.copy.copy(w.champion)
    m.review_cost_ratio = 0.1
    costs = load_params()["costs"]
    X = w.golden[0]
    pr = m.proba(X)
    d = m.decide(pr)
    pw = np.where(d == "defect", 1 - pr, pr)
    expect = np.where(d == "review", costs["reviewed_item"], costs["decision_error"] * pw).mean()
    assert np.isclose(C.expected_cost(m, X, costs), expect)
