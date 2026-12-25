import numpy as np
import pandas as pd

from shiftguard import clearstream as cs
from shiftguard.config import load_params
from shiftguard.simulate import frozen_params


def _toy(rng):
    rows, X = [], []
    for b in range(1, 5):
        for split, n in (("train", 240), ("test", 120)):
            lab = rng.choice(["a", "b", "c"], n, p=[0.2, 0.4, 0.4])
            for c in lab:
                rows.append({"bucket": b, "split": split, "label": c, "file": "x"})
                v = rng.normal(0, 1, 16)
                v[0] += 2.5 * (c == "a") + 0.3 * b  # the class signal, plus a slow drift over time
                X.append(v)
    return pd.DataFrame(rows), np.array(X)


def test_unit_runs_and_accounts():
    rng = np.random.default_rng(0)
    man, X = _toy(rng)
    p = frozen_params(load_params())
    p["model"] = {**p["model"], "pca_components": 8}
    cfg = {**p["amendment19"], **p["amendment26"], "last_bucket": 4, "n_labels": 60, "m_gate": 60}
    out = pd.DataFrame(cs.unit(p, man, X, "a", 1, True, cfg))
    assert set(out.policy) == set(cs.POLICIES)
    assert sorted(out.period.unique()) == [2, 3, 4]
    nu = out[out.policy == "no_update"]
    assert not nu.updated.any() and (nu.labels == 0).all()
    # updates only from period 3 (period 2 has no new labelled data), gated policies buy the holdout too
    assert (out[(out.period == 2)].labels == 0).all()
    assert (out[(out.period == 3) & (out.policy == "always_update")].labels == 60).all()
    assert (out[(out.period == 3) & (out.policy == "tuned_gate")].labels == 120).all()
    assert out[out.policy == "always_update"].updated.sum() == 2
    assert not out[~out.updated].harmful.any()


def test_oracle_is_a_lower_bound_on_its_two_extremes():
    rng = np.random.default_rng(1)
    man, X = _toy(rng)
    p = frozen_params(load_params())
    p["model"] = {**p["model"], "pca_components": 8}
    cfg = {**p["amendment19"], **p["amendment26"], "last_bucket": 4, "n_labels": 60, "m_gate": 60, "oracle": True}
    out = pd.DataFrame(cs.unit(p, man, X, "a", 2, False, cfg))
    tot = out.groupby("policy").cost.sum()
    # buying every period reproduces always_update and buying never reproduces no_update exactly
    assert tot["oracle"] <= min(tot["no_update"], tot["always_update"]) + 1e-6
    assert sorted(out[out.policy == "oracle"].period) == [2, 3, 4]
    plain = pd.DataFrame(cs.unit(p, man, X, "a", 2, False, {**cfg, "oracle": False}))
    pd.testing.assert_frame_equal(plain, out[out.policy != "oracle"].reset_index(drop=True))


def test_baselines_run_and_reject_all_never_deploys():
    rng = np.random.default_rng(3)
    man, X = _toy(rng)
    p = frozen_params(load_params())
    p["model"] = {**p["model"], "pca_components": 8}
    cfg = {
        **p["amendment19"],
        **p["amendment26"],
        **p["amendment27"],
        "last_bucket": 4,
        "n_labels": 60,
        "m_gate": 60,
        "nn_boot": 500,
        "nn_window": 40,
        "baselines": True,
    }
    out = pd.DataFrame(cs.unit(p, man, X, "a", 4, False, cfg))
    assert set(cs.BASELINES) <= set(out.policy)
    ra = out[out.policy == "reject_all"]
    assert not ra.updated.any() and ra.labels.sum() == 2 * 120
    # CARA and UPF buy the period's labels every period
    assert (out[(out.policy == "upf") & (out.period > 2)].labels == 60).all()
    plain = pd.DataFrame(cs.unit(p, man, X, "a", 4, False, {**cfg, "baselines": False}))
    keep = out[~out.policy.isin(cs.BASELINES)].reset_index(drop=True)
    pd.testing.assert_frame_equal(plain, keep)


def test_recover_policy_runs_without_changing_the_others_and_is_exact_on_a_census():
    rng = np.random.default_rng(5)
    man, X = _toy(rng)
    p = frozen_params(load_params())
    p["model"] = {**p["model"], "pca_components": 8}
    cfg = {**p["amendment19"], **p["amendment26"], "last_bucket": 4, "n_labels": 60, "m_gate": 60}
    rec = [{"name": "t", "s": 30, "k": 400, "a": 0.05, "reuse": True, "bound_first": False}]
    out = pd.DataFrame(cs.unit(p, man, X, "a", 6, False, {**cfg, "recover": rec}))
    r = out[out.policy == "rec_t"]
    assert len(r) == 3 and (r[r.period == 2].labels == 0).all()
    probed = r[r.rec_est.notna()]
    # k exceeds the disagreements: every one is labelled, so the estimate equals the truth on those images
    assert np.allclose(probed.rec_est, probed.rec_true, atol=1e-4)
    plain = pd.DataFrame(cs.unit(p, man, X, "a", 6, False, cfg))
    keep = out[out.policy != "rec_t"].drop(columns=[c for c in out if c.startswith("rec_")]).reset_index(drop=True)
    pd.testing.assert_frame_equal(plain, keep)
