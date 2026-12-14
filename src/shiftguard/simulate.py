"""Stage `stream`: replay production scenarios and compare intervention policies (E5-E8).

For every seed x scenario x policy the same stream of VisA stream-split images is replayed
in batches. Each policy sees only what a real system would see: its own predictions, the
input features, and verified labels that arrive `label_delay` batches late. Ground truth on
the independent test split is used ONLY to score the outcome (oracle metrics), never by a
policy.

Scenarios (change starts at batch `change_at`)
  stable          nothing changes
  lighting        dimmer lamp: inputs drift, accuracy barely moves (benign drift)
  prevalence      defect rate 10% -> 35%, images unchanged (label shift)
  blur            camera defocus: inputs drift and accuracy drops (harmful drift)
  contaminated    defocus + 35% of verified feedback labels flipped (faulty QA feed)
  failed_update   defocus; the first promoted model is deployed with a packaging fault

Policies
  static        never updates the model
  drift_only    conventional: retrain on drift, promote without checks
  shiftguard    the decision table + promotion gate + rollback (controller.py)
  ablations     shiftguard without one component (E7):
                sg_no_gate, sg_no_rollback, sg_no_investigate, sg_no_abstain, sg_no_label_check, and
                sg_naive_trigger (F1 point estimate instead of balanced accuracy + Wilson bound)
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score

from . import controller as C
from .config import load_params, path
from .drift import DriftMonitor
from .model import calibrated_deployable, fit_head

# the six scenarios used for tuning and for the main comparison
TUNING_SCENARIOS = ["stable", "lighting", "prevalence", "blur", "contaminated", "failed_update"]
# heavy_blur is PRE-REGISTERED and held out: never used for tuning or design. It is the case
# where retraining is expected to help (a defocus strong enough to hurt frozen DINOv2).
# Three NEW shift families, PRE-REGISTERED for the confirmatory run (docs/PREREGISTRATION.md):
# chosen and committed before any model or policy was run on them; never used for tuning.
NEW_FAMILY_SCENARIOS = ["camera_shift", "jpeg", "lens_dirt"]
SCENARIOS = TUNING_SCENARIOS + ["heavy_blur"] + NEW_FAMILY_SCENARIOS
POLICIES = [
    "static",
    "drift_only",
    "shiftguard",
    "sg_no_gate",
    "sg_no_rollback",
    "sg_naive_trigger",
    "sg_no_investigate",
    "sg_no_abstain",
    "sg_no_label_check",
]
# whether the scenario's change actually lowers accuracy is measured, not assumed:
# a retrain is "unnecessary" when the oracle accuracy of the deployed model had not dropped.


@dataclass
class World:
    """Everything fixed for one seed: features, splits, initial champion, drift monitor."""

    F: dict  # variant -> [N, d]
    y: np.ndarray
    idx: dict  # split -> indices
    champion: object
    monitor: DriftMonitor
    p: dict


def scenario_plan(name: str, t: int, cfg: dict) -> dict:
    after = t >= cfg["change_at"]
    variant = "clean"
    if after and name == "lighting":
        variant = "lighting"
    if after and name in ("blur", "contaminated", "failed_update"):
        variant = "blur"
    if after and name in ("heavy_blur", *NEW_FAMILY_SCENARIOS):
        variant = name
    rate = cfg["high_defect_rate"] if (after and name == "prevalence") else cfg["base_defect_rate"]
    return {"variant": variant, "rate": rate, "contaminate": after and name == "contaminated"}


def make_stream(world: World, scenario: str, seed: int) -> list[dict]:
    """Pre-draw the batches so every policy sees exactly the same images and label coins."""
    cfg = world.p["stream"]
    rng = np.random.default_rng(10_000 * seed + SCENARIOS.index(scenario))
    pool = world.idx["stream"]
    defects, normals = pool[world.y[pool] == 1], pool[world.y[pool] == 0]
    batches = []
    for t in range(cfg["n_batches"]):
        plan = scenario_plan(scenario, t, cfg)
        n_def = int(rng.binomial(cfg["batch_size"], plan["rate"]))
        items = np.concatenate(
            [rng.choice(defects, n_def, replace=True), rng.choice(normals, cfg["batch_size"] - n_def, replace=True)]
        )
        items = rng.permutation(items)
        flip = (rng.random(len(items)) < cfg["contamination"]) & plan["contaminate"]
        batches.append(
            {
                **plan,
                "items": items,
                "label_coin": rng.random(len(items)),
                "y_true": world.y[items],
                "y_feedback": np.where(flip, 1 - world.y[items], world.y[items]),
            }
        )
    return batches


def oracle_ba(model, world: World, variant: str) -> float:
    """Balanced accuracy on the held-out TEST split under the batch's conditions (scoring only)."""
    te = world.idx["test"]
    return float(balanced_accuracy_score(world.y[te], model.proba(world.F[variant][te]) >= model.threshold))


class Faulty:
    """The artifact that actually got deployed has a packaging bug: the serving code reads the
    feature vector in a different column order than the one the head was trained on. The gate
    checked the correct candidate, so only post-promotion monitoring can catch this."""

    def __init__(self, model):
        self.__dict__.update(copy.copy(model).__dict__)
        self._inner = model
        self.version = model.version + "-faulty"
        self._perm = None

    def proba(self, X):
        if self._perm is None:
            self._perm = np.random.default_rng(1234).permutation(X.shape[1])
        return self._inner.proba(X[:, self._perm])

    def decide(self, p):
        return self._inner.decide(p)


def run_policy(
    world: World, stream: list[dict], scenario: str, policy: str, seed: int, on_event=None
) -> tuple[dict, list]:
    """Replay one stream under one policy. `on_event(kind, t, model, info)` lets the registry
    stage mirror promotions, blocks and rollbacks into the MLflow Model Registry."""
    emit = on_event or (lambda *a: None)
    p = world.p
    cfg, ccfg = p["stream"], p["controller"]
    champ = copy.copy(world.champion)
    if policy == "sg_no_abstain":
        champ.margin = 0.0
    previous = None  # last approved champion, for rollback
    promoted_at, last_retrain, version = None, -(10**9), 1
    label_boost_until = -1
    fault_injected, fault_start, recovery = False, None, None
    labelled: list[tuple[int, int, int]] = []  # (batch, item, feedback label)
    log, counts = (
        [],
        dict.fromkeys(
            [
                "retrains",
                "promotions",
                "blocked",
                "rollbacks",
                "unnecessary_retrains",
                "harmful_updates",
                "prevalence_alerts",
                "label_alerts",
                "investigations",
                "verified_labels",
            ],
            0,
        ),
    )
    auto_err = rev = n = tp_auto = defects = defects_rev = fp_auto = normals = 0
    base_rev = max(champ.baseline.get("review_rate", 0.1), 0.02)
    base_rate = float(world.y[world.idx["train"]].mean())
    golden = (world.F["clean"][world.idx["val"]], world.y[world.idx["val"]])
    clean_oracle = oracle_ba(champ, world, "clean")
    n_train = len(world.idx["train"])

    def noise_fit(X, y):  # trusted training images weight 1, verified feedback weight 3 (as in retraining)
        w = np.r_[np.ones(n_train), np.full(len(y) - n_train, 3.0)]
        return fit_head(X, y, p["model"]["pca_components"], p["model"]["C"], seed, sample_weight=w)

    post_change_oracle = []

    for t, b in enumerate(stream):
        X = world.F[b["variant"]][b["items"]]
        prob = champ.proba(X)
        dec = champ.decide(prob)
        y = b["y_true"]
        auto = dec != "review"
        pred = dec == "defect"
        auto_err += int((auto & (pred != y.astype(bool))).sum())
        rev += int((~auto).sum())
        n += len(y)
        tp_auto += int((auto & pred & (y == 1)).sum())
        defects += int((y == 1).sum())
        defects_rev += int((~auto & (y == 1)).sum())
        fp_auto += int((auto & pred & (y == 0)).sum())
        normals += int((y == 0).sum())
        cur_oracle = oracle_ba(champ, world, b["variant"])
        if t >= cfg["change_at"]:
            post_change_oracle.append(cur_oracle)

        # verified labels: a share of each batch, arriving label_delay batches later
        rate = 1.0 if (t <= label_boost_until and policy != "sg_no_investigate") else cfg["label_rate"]
        for j in np.nonzero(b["label_coin"] < rate)[0]:
            labelled.append((t, int(b["items"][j]), int(b["y_feedback"][j])))
            counts["verified_labels"] += 1  # human QA cost: INVESTIGATE buys extra labels
        arrived = [(bt, i, lab) for bt, i, lab in labelled if bt <= t - cfg["label_delay"]]

        # ---------------------------------------------------------- signals
        s = C.Signals()
        recent = stream[max(0, t - ccfg["drift_window"] + 1) : t + 1]
        Xr = np.concatenate([world.F[b2["variant"]][b2["items"]] for b2 in recent])
        dr = world.monitor.check(Xr)
        s.input_drift, s.drift_share = dr["drift"], dr["drift_share"]
        s.uncertainty_high = bool(
            (dec == "review").mean() >= ccfg["uncertainty_ratio"] * base_rev and policy != "sg_no_abstain"
        )
        window = [(bt, i, lab) for bt, i, lab in arrived if bt > t - cfg["label_delay"] - ccfg["perf_window"]]
        if window:
            Xw = np.stack([world.F[stream[bt]["variant"]][i] for bt, i, _ in window])
            yw = np.array([lab for *_, lab in window])
            gw = np.array([i for _, i, _ in window])  # image ids: the same image can recur in the stream
            s.verified_defect_rate = float(yw.mean())
            if len(yw) >= ccfg["min_labels"] and yw.sum() >= ccfg["min_defects"] and yw.sum() < len(yw):
                pw = champ.proba(Xw) >= champ.threshold
                if policy == "sg_naive_trigger":
                    s.verified_ba = float(f1_score(yw, pw))
                    s.perf_degraded = s.verified_ba < champ.baseline["f1"] - ccfg["perf_drop"]
                else:
                    s.verified_ba, s.perf_degraded = C.verified_degradation(
                        yw, pw, champ.baseline["balanced_acc"], ccfg["perf_drop"], ccfg["confidence"]
                    )
            lo, hi = C.wilson_bounds(int(yw.sum()), len(yw), ccfg["confidence"])
            s.prevalence_shift = len(yw) >= ccfg["min_labels"] and (
                lo >= ccfg["prevalence_ratio"] * base_rate or hi <= base_rate / ccfg["prevalence_ratio"]
            )
        in_cooldown = t - last_retrain < ccfg["cooldown"]
        if s.perf_degraded and not in_cooldown and policy not in ("static", "drift_only", "sg_no_label_check"):
            # Are the labels that triggered the alarm themselves trustworthy? (recent window only)
            s.label_noise = C.feedback_noise(
                world.F["clean"][world.idx["train"]],
                world.y[world.idx["train"]],
                Xw,
                yw,
                noise_fit,
                seed=seed,
                groups=gw,
            )
            s.label_noise_high = s.label_noise > ccfg["gate"]["max_feedback_noise"]
        if promoted_at is not None and previous is not None and policy not in ("sg_no_rollback", "drift_only"):
            since = [(bt, i, lab) for bt, i, lab in arrived if bt >= promoted_at]
            if t - promoted_at <= ccfg["watch_batches"] + cfg["label_delay"] and len(since) >= ccfg["min_labels"] // 2:
                Xs = np.stack([world.F[stream[bt]["variant"]][i] for bt, i, _ in since])
                ys = np.array([lab for *_, lab in since])
                if 0 < ys.sum() < len(ys):
                    ba_new = balanced_accuracy_score(ys, champ.proba(Xs) >= champ.threshold)
                    ba_old = balanced_accuracy_score(ys, previous.proba(Xs) >= previous.threshold)
                    s.watch_regression = bool(ba_new < ba_old - 0.05)

        # ---------------------------------------------------------- decide
        if policy == "static":
            rule, action = "-", C.CONTINUE
        elif policy == "drift_only":
            rule, action = ("D1", C.RETRAIN) if (s.input_drift and not in_cooldown) else ("D2", C.CONTINUE)
        else:
            rule, action = C.decide(s, in_cooldown)

        gate_info = None
        if action == C.INVESTIGATE:
            counts["investigations"] += 1
            label_boost_until = t + 2
        elif action == C.ALERT_PREVALENCE:
            counts["prevalence_alerts"] += 1
        elif action == C.ALERT_LABELS:
            counts["label_alerts"] += 1
            last_retrain = t  # hold off re-testing the same suspect labels for a cooldown period
        elif action == C.ROLLBACK:
            counts["rollbacks"] += 1
            emit("rollback", t, previous, {"from": champ.version, "to": previous.version})
            champ, previous, promoted_at = previous, None, None
            if fault_injected and recovery is None:
                recovery = t - fault_start
        elif action == C.RETRAIN and len(arrived) >= ccfg["min_labels"]:
            counts["retrains"] += 1
            last_retrain = t
            if cur_oracle >= clean_oracle - 0.05:
                counts["unnecessary_retrains"] += 1
            rng = np.random.default_rng(seed * 997 + t)
            fb = arrived[-400:]
            Xf = np.stack([world.F[stream[bt]["variant"]][i] for bt, i, _ in fb])
            yf = np.array([lab for *_, lab in fb])
            items_f = np.array([i for _, i, _ in fb])
            use_gate = policy not in ("drift_only", "sg_no_gate")
            hold = np.zeros(len(fb), dtype=bool)
            train_rows = np.ones(len(fb), dtype=bool)
            if use_gate:
                # hold out 40% of the IMAGES seen recently (current conditions) for the gate; an image
                # that recurs in the stream is either all in the holdout or all in training
                recent_fb = np.array([bt > t - cfg["label_delay"] - 2 * ccfg["perf_window"] for bt, *_ in fb])
                recent_items = np.unique(items_f[recent_fb])
                hold_items = recent_items[rng.random(len(recent_items)) < 0.4]
                in_hold = np.isin(items_f, hold_items)
                hold = recent_fb & in_hold
                train_rows = ~in_hold
            # policies without a gate train on all of their verified feedback
            tr = world.idx["train"]
            Xtr = np.concatenate([world.F["clean"][tr], Xf[train_rows]])
            ytr = np.concatenate([world.y[tr], yf[train_rows]])
            w = np.concatenate([np.ones(len(tr)), np.full(train_rows.sum(), 3.0)])
            # same recipe as the initial champion: Platt calibration, threshold and review band on the
            # clean golden images only (never on the rows the head was fitted on)
            cand = calibrated_deployable(
                Xtr,
                ytr,
                golden[0],
                golden[1],
                champ.backbone,
                p["model"],
                seed,
                f"v{version + 1}",
                review_rate=0.0 if policy == "sg_no_abstain" else None,
                sample_weight=w,
            )
            if use_gate:
                if s.label_noise is None:  # label check ablated: the gate estimates it on the recent window
                    rw = [(bt, i, lab) for bt, i, lab in arrived if bt > t - cfg["label_delay"] - ccfg["perf_window"]]
                    Xn = np.stack([world.F[stream[bt]["variant"]][i] for bt, i, _ in rw])
                    yn = np.array([lab for *_, lab in rw])
                    gn = np.array([i for _, i, _ in rw])
                    s.label_noise = C.feedback_noise(
                        world.F["clean"][tr], world.y[tr], Xn, yn, noise_fit, seed=seed, groups=gn
                    )
                noise = s.label_noise
                gate_info = C.gate(champ, cand, golden, (Xf[hold], yf[hold]), noise, ccfg["gate"])
            if not use_gate or gate_info["passed"]:
                deployed = cand
                if scenario == "failed_update" and not fault_injected:
                    deployed, fault_injected, fault_start = Faulty(cand), True, t
                if oracle_ba(deployed, world, b["variant"]) < cur_oracle - 0.02:
                    counts["harmful_updates"] += 1
                previous, champ, promoted_at = champ, deployed, t + 1
                version += 1
                counts["promotions"] += 1
                emit("promote", t, cand, {"gate": gate_info, "deployed": deployed.version})
            else:
                counts["blocked"] += 1
                emit("block", t, cand, {"gate": gate_info})
        if fault_injected and recovery is None and not isinstance(champ, Faulty):
            recovery = t - fault_start

        log.append(
            {
                "t": t,
                "variant": b["variant"],
                "defect_rate": float(b["y_true"].mean()),
                "rule": rule,
                "action": action,
                "model": champ.version,
                "oracle_ba": cur_oracle,
                "batch_review_rate": float((dec == "review").mean()),
                "gate": gate_info,
                **{k: v for k, v in s.as_dict().items()},
            }
        )

    if fault_injected and recovery is None:
        recovery = len(stream) - fault_start
    out = {
        "seed": seed,
        "scenario": scenario,
        "policy": policy,
        "decision_errors": auto_err,
        "system_recall": (tp_auto + defects_rev) / max(defects, 1),
        "false_reject_rate": fp_auto / max(normals, 1),
        "review_coverage": rev / n,
        "post_change_oracle_ba": float(np.mean(post_change_oracle)),
        "recovery_batches": recovery if scenario == "failed_update" else np.nan,
        **counts,
    }
    return out, log


def build_world(p: dict, backbone: str, seed: int) -> World:
    proc = path(p["data"]["processed_dir"], "x").parent
    y = pd.read_csv(proc / "manifest.csv")["label"].to_numpy()
    split = pd.read_csv(proc / "splits.csv")[f"seed_{seed}"].to_numpy()
    idx = {s: np.nonzero(split == s)[0] for s in ("train", "val", "test", "stream")}
    F = dict(np.load(path(p["features"]["dir"], f"{backbone}.npz")))
    # the same calibrated recipe as E4 (train.py) and as every retrained candidate
    champ = calibrated_deployable(
        F["clean"][idx["train"]],
        y[idx["train"]],
        F["clean"][idx["val"]],
        y[idx["val"]],
        backbone,
        p["model"],
        seed,
        "v1",
    )
    c = p["controller"]
    mon = DriftMonitor(c["drift_pcs"], c["drift_alpha"], c["drift_share"], seed).fit(F["clean"][idx["train"]])
    return World(F, y, idx, champ, mon, p)


def run_seed(p: dict, backbone: str, seed: int) -> tuple[list, dict]:
    world = build_world(p, backbone, seed)
    rows, traces = [], {}
    for scenario in SCENARIOS:
        stream = make_stream(world, scenario, seed)
        for policy in POLICIES:
            out, log = run_policy(world, stream, scenario, policy, seed)
            rows.append(out)
            traces[f"{seed}|{scenario}|{policy}"] = log
    return rows, traces


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    from scipy import stats

    cols = [
        "decision_errors",
        "system_recall",
        "false_reject_rate",
        "review_coverage",
        "post_change_oracle_ba",
        "retrains",
        "unnecessary_retrains",
        "label_alerts",
        "promotions",
        "harmful_updates",
        "blocked",
        "rollbacks",
        "recovery_batches",
        "verified_labels",
        "investigations",
    ]
    rows = []
    for (sc, pol), g in df.groupby(["scenario", "policy"], sort=False):
        r = {"scenario": sc, "policy": pol, "n_seeds": len(g)}
        for c in cols:
            v = g[c].dropna().to_numpy(dtype=float)
            if len(v) == 0:
                continue
            h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
            r[c] = v.mean()
            r[c + "_ci95"] = h
        rows.append(r)
    return pd.DataFrame(rows)


def main() -> None:
    import argparse

    import mlflow

    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default=None)
    args = ap.parse_args()
    p = frozen_params(load_params())
    backbone = args.backbone or available_backbone(p)
    mlflow.set_tracking_uri(p["mlflow"]["tracking_uri"])
    mlflow.set_experiment(f"stream-controller-{backbone}")
    from joblib import Parallel, delayed

    results = Parallel(n_jobs=min(len(p["seeds"]), 5))(delayed(run_seed)(p, backbone, s) for s in p["seeds"])
    rows, traces = [], {}
    for seed_rows, seed_traces in results:
        rows += seed_rows
        traces.update(seed_traces)
    for out in rows:
        with mlflow.start_run(run_name=f"{out['scenario']}-{out['policy']}-s{out['seed']}"):
            mlflow.log_params({k: out[k] for k in ("seed", "scenario", "policy")} | {"backbone": backbone})
            mlflow.log_metrics({k: float(v) for k, v in out.items() if isinstance(v, (int, float)) and np.isfinite(v)})
    df = pd.DataFrame(rows)
    out_dir = path("results", "stream", "x").parent
    (out_dir / "backbone.txt").write_text(backbone + "\n")
    df.to_csv(out_dir / "stream_runs.csv", index=False)
    summarise(df).to_csv(out_dir / "stream_summary.csv", index=False)
    (out_dir / "stream_traces.json").write_text(json.dumps(traces, default=_json))


def _json(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


def frozen_params(p: dict) -> dict:
    """params.yaml with the controller thresholds selected by the `tune` stage (if it has run)."""
    sel = path("results", "tuning", "selected.json")
    if not sel.exists():
        return p
    q = copy.deepcopy(p)
    for key, value in json.loads(sel.read_text())["controller"].items():
        node = q["controller"]
        *parents, leaf = key.split(".")
        for k in parents:
            node = node[k]
        node[leaf] = value
    return q


def available_backbone(p: dict) -> str:
    """The production backbone named in params.yaml (`model.backbone`). There is no silent
    fallback: if its features are missing the pipeline stops and says how to get them."""
    b = p["model"]["backbone"]
    f = path(p["features"]["dir"], f"{b}.npz")
    if not f.exists():
        raise FileNotFoundError(
            f"{f} is missing. Run `dvc repro fetch_features` (copies the features published by the "
            "extract-features workflow), or run notebooks/colab_extract_features.ipynb. To run the whole "
            "pipeline on the handcrafted baseline instead, set model.backbone: handcrafted in params.yaml."
        )
    return b


if __name__ == "__main__":
    main()
