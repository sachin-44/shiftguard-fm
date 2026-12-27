"""The update check the system ships: should a retrained candidate replace the deployed model?

Both checks label only items on which the candidate and the deployed model disagree, since only there
can their errors differ (the identity goes back to Kaariainen 2005; DISCERN, Balachandran, arXiv
2609.17560, certifies a candidate from such labels alone). Every price is in false alarms.

  exact     ShiftGuard's rule (Amendments 34 and 43): labels disagreements without replacement at the
            looks 8, 16, 32, ...; bounds the saving exactly (hypergeometric), separately where the
            candidate says defect and where it says good; deploys when the lower bound on the saving over
            the periods left covers one harmful update, keeps the model when the upper bound cannot, and
            stops early when the best case no longer pays for the next labels (priced stopping).
  discern   DISCERN's check told the prices (Amendment 41): disagreements drawn with replacement, a
            predictable plug-in empirical-Bernstein confidence sequence on the price-weighted loss
            difference; deploys on SAFE (no regression beyond eps), keeps on REGRESSION.
  auto      exact when a label costs at least `tau` false alarms, else discern (tau = 2, fixed on
            Amendment 44's runs, with a miss priced at ten false alarms). Tested as Amendment 46 and not
            supported: cheaper than discern alone on every world, not shown cheaper than exact alone, and
            dearer on Real-IAD. So `exact` is the default and `auto` is offered, not chosen for you.

Each check is a faithful copy of the code the experiments ran (`clearstream._buy_decide` and
`clearstream._discern_decide`); tests/test_update_check.py checks that both reach the same decisions.
The order in which items are labelled is fixed by `seed` before any label is seen, which the
guarantees need. The function is stateless: call it with the two models' decisions on the new period's
unlabelled items and the labels gathered so far; it answers deploy, keep, or label (with the next
items to label).

    python -m shiftguard.update_check demo    # one simulated check, printed step by step
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field

import numpy as np

from .anytime import PrPlEB, gain_bounds, hypergeom_bounds, looks

METHODS = ("auto", "exact", "discern")
TAU = 2.0  # Amendment 46: the label price (in false alarms) at which the exact rule takes over


@dataclass(frozen=True)
class Prices:
    """Prices in units of one false alarm."""

    miss: float = 10.0
    false_alarm: float = 1.0
    label: float = 0.1
    harmful_update: float = 25.0

    def __post_init__(self) -> None:
        for k, v in asdict(self).items():
            if not np.isfinite(v) or v < 0:
                raise ValueError(f"price {k} must be a finite number >= 0, got {v}")
        if self.miss == 0 and self.false_alarm == 0:
            raise ValueError("a miss and a false alarm cannot both be free")


@dataclass
class Verdict:
    action: str  # "deploy", "keep" or "label"
    method: str  # the check that ran ("exact" or "discern")
    reason: str
    disagreement_share: float
    disagreements: int
    labelled: int  # distinct disagreements whose labels the check used
    saving_lo: float | None = None  # bounds on the saving per item, in false alarms
    saving_hi: float | None = None
    next_to_label: list[int] = field(default_factory=list)  # indices into the items given

    def to_dict(self) -> dict:
        return asdict(self)


def pick_method(prices: Prices, method: str = "exact", tau: float = TAU) -> str:
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    if method != "auto":
        return method
    return "exact" if prices.label >= tau * prices.false_alarm else "discern"


def _as_bool(a, name: str) -> np.ndarray:
    x = np.asarray(a)
    if x.ndim != 1:
        raise ValueError(f"{name} must be a flat list")
    if x.dtype != bool and not np.all(np.isin(x, (0, 1))):
        raise ValueError(f"{name} must hold booleans (True = defect)")
    return x.astype(bool)


def check(
    champion_says: Sequence[bool],
    candidate_says: Sequence[bool],
    labels: Mapping[int, bool] | None = None,
    *,
    prices: Prices | None = None,
    items_per_period: int,
    periods_left: int,
    decisions: int = 1,
    method: str = "exact",
    seed: int = 0,
    delta: float | None = None,
    k: int | None = None,
    kappa: float | None = 16.0,
    eps: float = 0.01,
    tau: float = TAU,
    batch: int = 8,
    _order=None,
) -> Verdict:
    """Decide whether the candidate should replace the deployed model.

    champion_says, candidate_says: each model's decision (True = defect) on the new period's unlabelled
    items. labels: true labels gathered so far, by item index (only disagreements are ever asked for).
    items_per_period and periods_left: how many items the chosen model will serve (the saving is priced
    over items_per_period x periods_left). decisions: how many checks share the error budget over the
    deployment (the experiments split delta over every period at which labels are on offer)."""
    prices = prices or Prices()
    champ, cand = _as_bool(champion_says, "champion_says"), _as_bool(candidate_says, "candidate_says")
    if len(champ) != len(cand) or len(champ) == 0:
        raise ValueError("both models must give one decision for each of the same, non-empty set of items")
    if items_per_period < 1 or periods_left < 1 or decisions < 1:
        raise ValueError("items_per_period, periods_left and decisions must be at least 1")
    labels = {int(i): bool(v) for i, v in (labels or {}).items()}
    bad = [i for i in labels if not 0 <= i < len(champ)]
    if bad:
        raise ValueError(f"labels given for items that do not exist: {bad[:5]}")
    m = pick_method(prices, method, tau)
    dis = np.flatnonzero(champ != cand)
    if m == "exact":
        return _exact(
            dis,
            cand,
            labels,
            len(champ),
            prices,
            items_per_period,
            periods_left,
            decisions,
            seed,
            0.10 if delta is None else delta,
            160 if k is None else k,
            kappa,
            _order,
        )
    return _discern(
        dis,
        cand,
        labels,
        len(champ),
        prices,
        decisions,
        seed,
        0.05 if delta is None else delta,
        200 if k is None else k,
        eps,
        batch,
        _order,
    )


def _exact(dis, cand, labels, n_items, prices, items, R, decisions, seed, delta, k, kappa, order=None) -> Verdict:
    """Amendment 43's rule, as in clearstream._buy_decide after the candidate is fitted."""
    wm, wf, price, harm = prices.miss, prices.false_alarm, prices.label, prices.harmful_update
    H = float(items)  # a decision error is priced through wm and wf
    weighted = not (wm == wf == 1.0)
    wmax = max(wm, wf)
    N = len(dis)
    D = N / n_items
    v = Verdict("keep", "exact", "", round(D, 5), N, 0)
    if N == 0 or D * wmax * H * R < harm:
        v.reason = "even a candidate right on every disagreement could not pay for one harmful update"
        return v
    sched = looks(N) if kappa is not None else looks(min(k, N))
    level = delta / (decisions * len(sched))
    if order is None:
        order = np.random.default_rng(seed).permutation(dis)
    order = np.asarray(order)[: N if kappa is not None else min(k, N)]
    n_known = 0
    while n_known < len(order) and int(order[n_known]) in labels:
        n_known += 1
    yo = np.array([labels[int(i)] for i in order[:n_known]], bool)
    says = cand[order[:n_known]]
    says_all = cand[dis]
    for n in [m for m in sched if m < len(order)] + [len(order)]:
        if n > n_known:
            v.action, v.reason = "label", f"label disagreements up to the next look ({n})"
            v.next_to_label = [int(i) for i in order[n_known:n]]
            return v
        v.labelled = n
        if weighted:
            lo_sum = hi_sum = 0.0
            for grp_true, val_right, val_wrong in ((True, wm, -wf), (False, wf, -wm)):
                grp = says[:n] == grp_true
                Ng = int(np.sum(says_all == grp_true))
                ng = int(np.sum(grp))
                if Ng == 0:
                    continue
                r = int(np.sum(grp & (says[:n] == yo[:n])))
                r_lo, r_hi = hypergeom_bounds(Ng, ng, r, level / 2) if ng else (0, Ng)
                lo_sum += val_right * r_lo + val_wrong * (Ng - r_lo)
                hi_sum += val_right * r_hi + val_wrong * (Ng - r_hi)
            lo, hi = lo_sum / N, hi_sum / N
        else:
            wins = int(np.sum(says[:n] == yo[:n]))
            lo, hi = gain_bounds(N, n, wins, n - wins, level)
        v.saving_lo, v.saving_hi = round(D * lo, 6), round(max(D * hi, 0.0), 6)
        if D * lo * H * R >= harm:
            v.action, v.reason = "deploy", "the lower bound on the saving covers one harmful update"
            return v
        if D * hi * H * R < harm:
            v.action, v.reason = "keep", "the upper bound on the saving cannot cover one harmful update"
            return v
        if kappa is not None:
            nxt = next((m for m in sched if m > n), None)
            if nxt is not None and D * hi * H * R - harm < kappa * (nxt - n) * price:
                v.action, v.reason = "keep", "the best case no longer pays for the next labels"
                return v
    v.action, v.reason = "keep", "every label allowed was used without proving the saving"
    return v


def _loss_diff(cand_says_pos: bool, truth: bool, wm: float, wf: float) -> float:
    """loss(candidate) - loss(deployed) on a disagreement (the deployed model says the opposite)."""
    if cand_says_pos:
        return -wm if truth else wf
    return -wf if not truth else wm


def _discern(dis, cand, labels, n_items, prices, decisions, seed, delta, k, eps, batch, draws=None) -> Verdict:
    """DISCERN told the prices, as in clearstream._discern_decide after the candidate is fitted."""
    wm, wf = prices.miss, prices.false_alarm
    B = max(wm, wf)
    N = len(dis)
    D = N / n_items
    v = Verdict("keep", "discern", "", round(D, 5), N, 0)
    if B * D < eps:
        v.action, v.reason = "deploy", "SAFE without labels: the models disagree too rarely to regress by eps"
        return v
    rng = np.random.default_rng(seed)
    nxt_draw = iter(draws) if draws is not None else None
    cs, seen = PrPlEB(delta / decisions), {}
    while True:
        i = int(next(nxt_draw)) if nxt_draw is not None else int(dis[rng.integers(N)])
        if i not in seen:
            if len(seen) >= k:
                v.action, v.reason = "keep", f"{k} distinct labels used without a verdict"
                return v
            if i not in labels:
                v.action, v.reason = "label", "label the next disagreements drawn"
                v.next_to_label = _next_new(i, seen, labels, dis, rng, nxt_draw, batch, k)
                return v
            seen[i] = _loss_diff(bool(cand[i]), labels[i], wm, wf)
            v.labelled = len(seen)
        lo, hi = cs.update((seen[i] + B) / (2 * B))
        v.saving_lo, v.saving_hi = round(D * (B - 2 * B * hi), 6), round(D * (B - 2 * B * lo), 6)
        if len(seen) == N:
            g = -D * float(np.mean(list(seen.values())))
            v.saving_lo = v.saving_hi = round(g, 6)
            ok = -g < eps
            v.action = "deploy" if ok else "keep"
            v.reason = "every disagreement labelled: the loss difference is exact"
            return v
        if D * (2 * B * hi - B) < eps:
            v.action, v.reason = "deploy", "SAFE: the candidate is not worse by more than eps"
            return v
        if D * (2 * B * lo - B) > 0:
            v.action, v.reason = "keep", "REGRESSION: the candidate is worse"
            return v


def _next_new(first, seen, labels, dis, rng, nxt_draw, batch, k) -> list[int]:
    out = [first]
    budget = k - len(seen)
    tries = 0
    while len(out) < min(batch, budget) and tries < 50 * batch:
        tries += 1
        try:
            i = int(next(nxt_draw)) if nxt_draw is not None else int(dis[rng.integers(len(dis))])
        except StopIteration:
            break
        if i not in seen and i not in labels and i not in out:
            out.append(i)
    return out


def demo(seed: int = 0) -> list[dict]:
    """A simulated check: 4,000 items, a candidate that fixes 60% of the deployed model's misses."""
    rng = np.random.default_rng(seed)
    y = rng.random(4000) < 0.1
    champ = np.where(rng.random(4000) < 0.12, ~y, y)
    cand = champ.copy()
    fix = np.flatnonzero((champ != y) & (rng.random(4000) < 0.6))
    cand[fix] = y[fix]
    brk = np.flatnonzero((champ == y) & (rng.random(4000) < 0.02))
    cand[brk] = ~y[brk]
    steps, labels = [], {}
    for method in ("exact", "discern"):
        labels = {}
        while True:
            vd = check(champ, cand, labels, items_per_period=4000, periods_left=5, method=method, seed=seed)
            steps.append(vd.to_dict() | {"next_to_label": len(vd.next_to_label)})
            if vd.action != "label":
                break
            labels.update({i: bool(y[i]) for i in vd.next_to_label})
    return steps


if __name__ == "__main__":
    if sys.argv[1:] == ["demo"]:
        for s in demo():
            print(json.dumps(s))
