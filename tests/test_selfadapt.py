from shiftguard.selfadapt import DECLARED, POLICIES, flatten, summarise


def _row(seed, harmful):
    pol = {
        k: {
            "ba_shifted": 0.7,
            "ba_clean": 0.8,
            "recall_shifted": 0.6,
            "updated": k != "no_update",
            "harmful": harmful and k == "selftrain",
            "labels": 0,
            "cost": 1.0,
        }
        for k in POLICIES
    }
    return {"seed": seed, "backbone": "b", "shift": "s", "policies": pol}


def test_summary_counts_harmful_updates():
    s = summarise(flatten([_row(1, True), _row(2, False)]))
    assert s["selftrain"]["harmful_n"] == 1 and s["selftrain"]["harmful_share"] == 0.5
    assert s["no_update"]["update_share"] == 0.0


def test_declared_tests_name_known_policies():
    assert len(DECLARED) == 5
    for _metric, a, b, sign in DECLARED:
        assert a in POLICIES and b in POLICIES and sign in (-1, 1)
