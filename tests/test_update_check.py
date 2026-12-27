"""The shipped update check (src/shiftguard/update_check.py) must decide exactly as the experiment code
did, keep its error rate, and refuse bad input."""

import numpy as np
import pytest

from shiftguard import clearstream as cs
from shiftguard.update_check import Prices, check, demo, pick_method


class _Model:
    def __init__(self, col: int):
        self.col, self.threshold = col, 0.5

    def proba(self, X):
        return X[:, self.col]


class _Rng:
    """Scripted stand-in for the experiment's generator, so both codes see the same order and draws."""

    def __init__(self, ints=()):
        self.ints = iter(ints)

    def choice(self, pool, s, replace=False):
        return np.asarray(pool)[:s]

    def permutation(self, a):
        return np.asarray(a)[::-1]

    def integers(self, n):
        return next(self.ints)


def _world(seed: int, n: int = 600, fix: float = 0.5, brk: float = 0.03):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.15).astype(int)
    champ = np.where(rng.random(n) < 0.15, 1 - y, y)
    cand = champ.copy()
    f = (champ != y) & (rng.random(n) < fix)
    cand[f] = y[f]
    b = (champ == y) & (rng.random(n) < brk)
    cand[b] = 1 - y[b]
    X = np.c_[cand * 0.8 + 0.1, champ * 0.8 + 0.1]  # column 0: candidate, column 1: deployed model
    return X, y


CFG = {"last_bucket": 10, "first_bucket": 1, "horizon_items": 400, "miss_weight": 10.0, "fa_weight": 1.0}
COSTS = {"verified_label": 0.1, "harmful_update": 25.0, "decision_error": 1.0}


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("fix,brk", [(0.5, 0.03), (0.05, 0.05), (0.3, 0.0)])
def test_exact_matches_experiment(seed, fix, brk):
    X, y = _world(seed, fix=fix, brk=brk)
    s, pool = 50, np.arange(len(y))
    v = {"name": "strat_k16", "kind": "buy", "s": s, "k": 160, "delta": 0.10, "strat": True, "kappa": 16}
    st = {"v": v, "rng": _Rng(), "rows": np.array([], int), "labels": np.array([], int)}
    cand = _Model(0)
    n_lab, got, _ = cs._buy_decide(st, _Model(1), 3, pool, lambda *a: cand, X, y, CFG, COSTS, False)
    U = np.setdiff1d(pool, pool[:s])
    pos = {int(r): i for i, r in enumerate(U)}
    champ_says, cand_says = X[U, 1] >= 0.5, X[U, 0] >= 0.5
    dis = U[champ_says != cand_says]
    order = [pos[int(r)] for r in dis[::-1]]
    labels = {pos[int(r)]: bool(y[r]) for r in dis}
    out = check(
        champ_says, cand_says, labels, items_per_period=400, periods_left=8, decisions=8, method="exact", _order=order
    )
    assert out.action == ("deploy" if got is not None else "keep")
    assert s + out.labelled == n_lab or (out.labelled == 0 and n_lab == s)


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("fix,brk", [(0.5, 0.03), (0.05, 0.05), (0.3, 0.0)])
def test_discern_matches_experiment(seed, fix, brk):
    X, y = _world(seed, fix=fix, brk=brk)
    s, pool = 50, np.arange(len(y))
    U = np.setdiff1d(pool, pool[:s])
    champ_says, cand_says = X[U, 1] >= 0.5, X[U, 0] >= 0.5
    dis = U[champ_says != cand_says]
    ints = np.random.default_rng(100 + seed).integers(len(dis), size=20000) if len(dis) else []
    v = {"name": "discern_w", "kind": "discern", "s": s, "k": 200, "eps": 0.01, "delta": 0.05, "weighted": True}
    st = {"v": v, "rng": _Rng(ints), "rows": np.array([], int), "labels": np.array([], int)}
    cand = _Model(0)
    n_lab, got, _ = cs._discern_decide(st, _Model(1), 3, pool, lambda *a: cand, X, y, CFG, COSTS, False)
    pos = {int(r): i for i, r in enumerate(U)}
    draws = [pos[int(dis[j])] for j in ints]
    labels = {pos[int(r)]: bool(y[r]) for r in dis}
    out = check(
        champ_says, cand_says, labels, items_per_period=400, periods_left=8, decisions=8, method="discern", _order=draws
    )
    assert out.action == ("deploy" if got is not None else "keep")
    assert s + out.labelled == n_lab


def test_labels_are_asked_for_and_the_loop_ends():
    steps = demo(seed=3)
    assert steps[0]["action"] == "label" and steps[0]["method"] == "exact"
    ends = [s for s in steps if s["action"] != "label"]
    assert len(ends) == 2 and {e["method"] for e in ends} == {"exact", "discern"}


def test_auto_picks_by_label_price():
    assert pick_method(Prices(label=0.1)) == "exact"  # the default, after Amendment 46
    assert pick_method(Prices(label=0.1), "auto") == "discern"
    assert pick_method(Prices(label=1.9), "auto") == "discern"
    assert pick_method(Prices(label=2.0), "auto") == "exact"
    assert pick_method(Prices(label=5.0), "auto") == "exact"
    assert pick_method(Prices(label=5.0), "discern") == "discern"


def test_exact_rarely_deploys_a_candidate_that_saves_nothing():
    """No gain anywhere: the candidate fixes as many disagreements as it breaks. Over many worlds the rule
    must deploy at most delta of the time (it is far below: the bound is conservative)."""
    deployed = 0
    for seed in range(200):
        rng = np.random.default_rng(seed)
        n = 2000
        champ = rng.random(n) < 0.1
        cand = champ.copy()
        flip = rng.choice(n, 200, replace=False)
        cand[flip] = ~cand[flip]
        y = champ.copy()
        y[flip[:100]] = cand[flip[:100]]  # candidate right on half the disagreements: no gain at equal prices
        labels = {int(i): bool(y[i]) for i in flip}
        out = check(
            champ,
            cand,
            labels,
            prices=Prices(miss=1, false_alarm=1),
            items_per_period=n,
            periods_left=5,
            method="exact",
            seed=seed,
        )
        deployed += out.action == "deploy"
    assert deployed / 200 <= 0.10


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        check([True, False], [True], items_per_period=10, periods_left=1)
    with pytest.raises(ValueError):
        check([True, False], [True, True], {5: True}, items_per_period=10, periods_left=1)
    with pytest.raises(ValueError):
        check([True], [False], items_per_period=0, periods_left=1)
    with pytest.raises(ValueError):
        Prices(label=-1)
    with pytest.raises(ValueError):
        check([2, 3], [0, 1], items_per_period=10, periods_left=1)
    with pytest.raises(ValueError):
        check([True], [False], items_per_period=10, periods_left=1, method="vote")


def test_identical_models_are_never_worth_checking():
    out = check([True, False, False], [True, False, False], items_per_period=100, periods_left=3, method="exact")
    assert out.action == "keep" and out.disagreements == 0
