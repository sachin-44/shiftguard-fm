"""Amendment 49's CPU decision step (src/shiftguard/ftstream.py) on a small synthetic stream."""

import numpy as np

from shiftguard.config import load_params
from shiftguard.ftstream import decide


def _fake(tmp_path, world="a35_m2ad_light"):
    rng = np.random.default_rng(0)
    p = load_params()
    w = p["amendment49"]["worlds"][world]
    first, last = w["first_bucket"], w["last_bucket"]
    n_per = 120
    b = np.repeat(np.arange(first, last + 1), n_per)
    y = (rng.random(len(b)) < 0.3).astype(int)
    test = rng.random(len(b)) < 0.3
    tr1 = np.nonzero((b == first) & ~test)[0]
    cal = tr1[: len(tr1) // 3]
    steps = [first] + list(range(first + 2, last + 1))
    bought = [np.array([], int)] + [
        rng.choice(np.nonzero((b == t - 1) & ~test)[0], 10, replace=False) for t in steps[1:]
    ]
    # candidate k gets better on periods after it: a noisy score of the truth whose noise falls with k
    P = np.stack([np.clip(y + rng.normal(0, 0.9 - 0.06 * k, len(y)), 0.01, 0.99) for k in range(len(steps))])
    f = tmp_path / f"{world}_Fake_1.npz"
    np.savez_compressed(
        f,
        y=y,
        b=b,
        test=test,
        cal=cal,
        steps=np.array(steps),
        bought=np.array(bought, dtype=object),
        P_ft=P,
        P_fz=P[::-1].copy(),
    )
    return f, p


def test_decide_runs_every_policy_and_the_oracle_is_cheapest(tmp_path):
    f, p = _fake(tmp_path)
    for kind in ("ft", "fz"):
        r = decide(f, kind, "a35_m2ad_light", p)
        tot = r.groupby("policy").cost.sum()
        assert set(tot.index) == {"no_update", "always_update", "rule", "discern", "oracle"}
        assert tot["oracle"] <= tot.min() + 1e-9
        assert r.groupby("policy").period.nunique().eq(9).all()  # periods 2 to 10
