import numpy as np
import pandas as pd

from shiftguard.data import SPLITS, duplicate_groups, leakage_audit, make_splits

FRACS = {"train": 0.4, "val": 0.15, "test": 0.15, "stream": 0.3}


def manifest(n=200):
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "id": [f"img{i}" for i in range(n)],
            "category": rng.choice(["a", "b"], n),
            "label": (rng.random(n) < 0.15).astype(int),
            "sha1": [f"h{i}" for i in range(n)],
        }
    )


def test_splits_are_stratified_and_complete():
    m = manifest()
    s = make_splits(m, FRACS, [0, 1])
    for col in ("seed_0", "seed_1"):
        assert set(s[col]) == set(SPLITS)
        for split in SPLITS:
            share = (s[col] == split).mean()
            assert abs(share - FRACS[split]) < 0.05
    assert not (s.seed_0 == s.seed_1).all()  # seeds give different splits


def test_near_duplicates_stay_in_one_split():
    m = manifest()
    same = m.index[(m.category == "a") & (m.label == 0)][:6]
    pairs = [(int(same[i]), int(same[i + 1])) for i in range(5)]
    groups = duplicate_groups(len(m), pairs)
    s = make_splits(m, FRACS, [0, 1, 2], groups)
    for col in ("seed_0", "seed_1", "seed_2"):
        assert s.loc[same, col].nunique() == 1


def test_audit_flags_cross_split_exact_duplicate():
    m = manifest(40)
    m.loc[1, "sha1"] = m.loc[0, "sha1"]
    s = pd.DataFrame({"id": m.id, "seed_0": ["train"] + ["test"] + ["val"] * 38})
    images = (np.random.default_rng(0).random((40, 32, 32, 3)) * 255).astype(np.uint8)
    rep = leakage_audit(m, s, images)
    assert rep["seeds"]["seed_0"]["cross_split_exact_duplicates"] == 1
    assert rep["passed"] is False


def test_mixed_label_group_stays_in_one_split():
    import numpy as np
    import pandas as pd

    from shiftguard.data import make_splits

    n = 200
    m = pd.DataFrame({"id": [f"i{k}" for k in range(n)], "category": "a", "label": [1] * 20 + [0] * 180})
    groups = np.arange(n)
    groups[25] = groups[3]  # a normal image grouped with a defective one
    fr = {"train": 0.4, "val": 0.15, "test": 0.15, "stream": 0.3}
    s = make_splits(m, fr, [0, 1, 2, 3], groups)
    for c in [c for c in s.columns if c.startswith("seed_")]:
        assert s.loc[3, c] == s.loc[25, c]
