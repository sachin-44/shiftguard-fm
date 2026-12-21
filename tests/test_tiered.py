from shiftguard import tiered


def test_declared_family_is_three_directional_tests():
    assert len(tiered.DECLARED) == 3
    assert {d[1] for d in tiered.DECLARED} == {"tiered"}
    assert all(d[3] == -1 for d in tiered.DECLARED)


def test_flatten_and_summarise():
    rows = [
        {
            "seed": s,
            "backbone": "b",
            "shift": "x",
            "source": "clean",
            "policies": {
                p: {"ba_shifted": 0.7, "harmful": 0, "labels": 0, "cost": 1.0, "direct": True} for p in tiered.POLICIES
            },
        }
        for s in (1, 2)
    ]
    out = tiered.summarise(tiered.flatten(rows))
    assert set(out) == set(tiered.POLICIES)
    assert out["tiered"]["cost"] == 1.0


def test_amendment20_family():
    from shiftguard import tiered3

    assert len(tiered3.DECLARED) == 4
    assert {d[0] for d in tiered3.DECLARED} == {"visa", "real"}
    assert set(tiered3.PARTS) >= {"mvtec2", "m2ad_view", "m2ad_light", "realiad"}
