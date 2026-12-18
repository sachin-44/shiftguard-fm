"""Amendment 6 design record: how the nearest-neighbour drift test was chosen.

Runs ONLY on the VisA tuning seeds (100-102) with DINOv2, never on a confirmatory seed and never on
Real-IAD, MVTec AD 2 or KSDD2. For each of the eight variants tried (nearest-neighbour count k,
window statistic, alpha) it records the share of pre-change checks that alarmed (false alarms) and
the share of post-change checks that alarmed per scenario, next to the existing K-S rule. The
variant written into docs/AMENDMENT_6.md (k=1, median, alpha 0.01) was picked from this table:
no pre-change alarm, every harmful synthetic shift caught at least as often as by the K-S rule.
Note: heavy_blur, held out from tuning since the first pre-registration, is in this table; that
is disclosed in docs/AMENDMENT_6.md.

  PYTHONPATH=src python scripts/design_nn_drift.py   # writes results/amendment6/design_tuning_seeds.json
"""

import json

import numpy as np

from shiftguard import simulate as S
from shiftguard.config import load_params, path

SCEN = S.TUNING_SCENARIOS + ["heavy_blur", "noise"]


def nn(R, X, k=1):
    Rn = R / np.linalg.norm(R, axis=1, keepdims=True)
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    s = Xn @ Rn.T
    return 1 - (np.sort(s, 1)[:, -k:].mean(1) if k > 1 else s.max(1))


def main() -> None:
    p = S.frozen_params(load_params())
    stats = {"median": np.median, "mean": np.mean}
    res: dict = {}
    for seed in p["tuning"]["seeds"]:
        w = S.build_world(p, "dinov2_vits14", seed)
        R = w.F["clean"][w.idx["train"]]
        streams = {sc: S.make_stream(w, sc, seed) for sc in SCEN}
        for sc, st in streams.items():
            for t in range(len(st)):
                rec = st[max(0, t - 3) : t + 1]
                X = np.concatenate([w.F[b["variant"]][b["items"]] for b in rec])
                res.setdefault(("ks", sc, t >= 8), []).append(w.monitor.check(X)["drift"])
        for k in (1, 5):
            cal = nn(R, w.F["clean"][w.idx["val_cal"]], k)
            rng = np.random.default_rng(seed)
            for sn, f in stats.items():
                boots = {
                    n: np.array([f(cal[rng.integers(0, len(cal), n)]) for _ in range(20000)]) for n in (25, 50, 75, 100)
                }
                for sc, st in streams.items():
                    for t in range(len(st)):
                        rec = st[max(0, t - 3) : t + 1]
                        X = np.concatenate([w.F[b["variant"]][b["items"]] for b in rec])
                        pv = (boots[len(X)] >= f(nn(R, X, k))).mean()
                        for a in (0.01, 0.001):
                            res.setdefault((f"k{k}_{sn}_a{a}", sc, t >= 8), []).append(bool(pv < a))
    out = {}
    for name in ["ks"] + [f"k{k}_{sn}_a{a}" for k in (1, 5) for sn in stats for a in (0.01, 0.001)]:
        out[name] = {
            "pre_change_alarm_share": round(float(np.mean([np.mean(res[(name, sc, False)]) for sc in SCEN])), 3),
            "post_change_alarm_share": {sc: round(float(np.mean(res[(name, sc, True)])), 2) for sc in SCEN},
        }
    out["chosen"] = "k1_median_a0.01"
    out["seeds"] = p["tuning"]["seeds"]
    f = path("results", "amendment6", "design_tuning_seeds.json")
    f.write_text(json.dumps(out, indent=1) + "\n")
    for kname, v in out.items():
        print(kname, v)


if __name__ == "__main__":
    main()
