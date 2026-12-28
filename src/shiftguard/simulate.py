"""Stage `stream`: replay production scenarios and compare intervention policies (E5-E8).

For every seed x scenario x policy the same stream of stream-split images is replayed in
batches. Each policy sees only what a real system would see: its own predictions, the input
features, and verified labels that arrive `label_delay` batches late. Ground truth on the
independent test split is used ONLY to score the outcome (oracle metrics), never by a policy.

Scenarios (change starts at batch `change_at`)
  stable          nothing changes
  lighting        dimmer lamp: inputs drift, accuracy barely moves (benign drift)
  prevalence      defect rate 10% -> 35%, images unchanged (label shift)
  blur            camera defocus: inputs drift and accuracy drops (harmful drift)
  contaminated    defocus + 35% of verified feedback labels flipped (faulty QA feed)
  failed_update   defocus; the first promoted model is deployed with a packaging fault
  heavy_blur, camera_shift, jpeg, lens_dirt   pre-registered held-out shifts (never tuned on)
  noise           sensor noise: Amendment 1 TUNING-ONLY scenario (never in a test suite)
  ext_*, real_*   MVTec AD 2 external evaluation (real lighting changes, Amendment 1)

Policies (Amendment 1 adds the baselines marked *, and sg_budget)
  static          never updates the model
  drift_only      retrain on drift, promote without checks
  drift_gate*     retrain on drift, through the same promotion gate (no decision table, no rollback)
  periodic*       retrain every K batches (K tuned like the controller), through the gate
  shadow*         on drift, run the candidate artifact in shadow for `shadow_batches`; promote only if
                  it beats the champion on the verified labels of that period (and the golden check)
  unc_review*     never retrains; while drift or uncertainty is flagged, widen the human-review band
  *_m             the same baseline with its verified-label rate raised to match the labels that
                  ShiftGuard bought on that seed and scenario (label-budget-matched)
  shiftguard      the decision table + promotion gate + rollback (controller.py)
  sg_budget       ShiftGuard whose INVESTIGATE step is taken only when the label-free expected
                  error increase, valued over a payback horizon, exceeds the cost of the labels
  sg_patience     Amendment 2: ShiftGuard that does not re-open an investigation within
                  `patience.reinvestigate_after` batches of the last one, unless the drift signal
                  went quiet in between (a new drift episode). Everything else is ShiftGuard.
  ablations       shiftguard without one component (E7): sg_no_gate, sg_no_rollback,
                  sg_no_investigate, sg_no_abstain, sg_no_label_check, and sg_naive_trigger (F1 point
                  estimate instead of balanced accuracy + Wilson bound), sg_no_artifact_check
                  (Amendment 1: no packaged-artifact parity check before promotion),
                  sg_no_prevalence_rule (Amendment 2, exploratory: without rule R4)
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score

from . import controller as C
from .config import load_params, path
from .drift import DriftMonitor, NNDriftMonitor
from .model import calibrated_deployable, expected_error, fit_head

# the six scenarios of the main comparison (the original tuning set)
TUNING_SCENARIOS = ["stable", "lighting", "prevalence", "blur", "contaminated", "failed_update"]
# heavy_blur is PRE-REGISTERED and held out: never used for tuning or design.
# Three NEW shift families, PRE-REGISTERED for the confirmatory run (docs/PREREGISTRATION.md):
# chosen and committed before any model or policy was run on them; never used for tuning.
NEW_FAMILY_SCENARIOS = ["camera_shift", "jpeg", "lens_dirt"]
SCENARIOS = TUNING_SCENARIOS + ["heavy_blur"] + NEW_FAMILY_SCENARIOS  # the confirmatory suite
TUNE_ONLY_SCENARIOS = ["noise"]  # Amendment 1: strong shift used only for tuning
EXTERNAL_SCENARIOS = ["ext_stable", "real_lighting", "real_lighting_contaminated", "real_lighting_failed_update"]
# Amendment 8 (docs/AMENDMENT_8.md): changes that come in SLOWLY or touch only PART of the line.
# gradual_*: the share of shifted images grows from 1/8 at the change to all of them 8 batches later;
# partial_*: a fixed 30% of the images is shifted from the change on. Transform worlds (VisA,
# KSDD2) shift a fixed per-image subset; external worlds (real photographs) draw each slot from the
# shifted pool with that probability.
GRADUAL_BATCHES, PARTIAL_SHARE = 8, 0.3
A8_SHIFTS = ["blur", "lighting", "camera_shift"]
A8_SCENARIOS = [f"{k}_{v}" for k in ("gradual", "partial") for v in A8_SHIFTS]
A8_EXTERNAL_SCENARIOS = ["ext_gradual", "ext_partial"]
_ALL = SCENARIOS + TUNE_ONLY_SCENARIOS + EXTERNAL_SCENARIOS + A8_SCENARIOS + A8_EXTERNAL_SCENARIOS
SCENARIO_INDEX = {name: i for i, name in enumerate(_ALL)}  # seeds the stream draw (unchanged for the first ten)

BASELINES = [
    "static",
    "drift_only",
    "drift_only_m",
    "drift_gate",
    "drift_gate_m",
    "periodic",
    "periodic_m",
    "shadow",
    "shadow_m",
    "unc_review",
    "ddm",  # Amendment 3: classic error-rate drift detector (DDM, Gama et al. 2004) on verified labels
    "ddm_gate",  # the same trigger behind ShiftGuard's gate
]
ABLATIONS = [
    "sg_no_gate",
    "sg_no_rollback",
    "sg_naive_trigger",
    "sg_no_investigate",
    "sg_no_abstain",
    "sg_no_label_check",
    "sg_no_artifact_check",  # Amendment 1: without the packaged-artifact parity check
    "sg_no_prevalence_rule",  # Amendment 2 (exploratory): without rule R4
]
# Amendment 8: cost-aware abstention added to an existing policy (name -> policy it extends).
# Not in POLICIES, so earlier stages run exactly as before; Amendment 8 passes them explicitly.
COST_AWARE = {
    "static_chow": "static",
    "unc_review_chow": "unc_review",
    "drift_only_chow": "drift_only",
    "drift_gate_chow": "drift_gate",
    "ddm_gate_chow": "ddm_gate",
    "sg_chow": "sg_review",
}
# Amendment 9 (docs/AMENDMENT_9.md): policies that LEARN FROM THE REVIEWS the cost-aware rule asks
# for. Every reviewed image comes back with the reviewer's label (no extra price: the review is
# already paid), the cost-aware rule (Chow) stays on, and a candidate is promoted only if its
# estimated cost per image beats the deployed model's (cost gate, controller.cost_gate). Opt-in by
# name, so earlier stages run exactly as before.
LEARNING = {
    "sg_learn": "sg_learn",  # decision table + cost trigger R7 + cost gate + rollback
    "drift_gate_learn": "drift_gate",  # retrain on every drift alarm, through the cost gate
    "periodic_learn": "periodic",  # retrain every K batches, through the cost gate
    # Amendment 10: sg_learn that retrains ONLY on cost evidence (R7), never on the accuracy alarm
    # R3; "_lean" buys verified labels at the lower declared rate amendment10.lean_label_rate
    "sg_cost": "sg_learn",
    "sg_cost_lean": "sg_learn",
    # Amendment 10: buys NO labels until the (label-free) drift check fires; then one investigation
    # per drift episode, the cost trigger R7 and the cost gate; labels again only to watch a promotion
    "sg_demand": "sg_learn",
    # Amendment 11: sg_cost buying verified labels at the low declared rate amendment11.label_rate,
    # with every label window widened so that it holds as many labels as at the protocol's rate
    "sg_lean": "sg_learn",
}
# Amendment 10 (docs/AMENDMENT_10.md): LABEL-FREE variants. They buy no verified labels; the only
# labels are those that come with the reviews the cost-aware rule already pays for. Opt-in by name.
FREE = {
    "static_free": "static_chow",  # the rule alone, buying no labels
    "sg_free": "sg_learn",  # learns from reviews; label-free cost trigger R8; cost gate on reviewed hold-out
    "periodic_free": "periodic_learn",  # retrain every K batches on reviewed images, same gate
    "drift_gate_free": "drift_gate_learn",  # retrain on every drift alarm on reviewed images, same gate
}
POLICIES = BASELINES + ["shiftguard", "sg_budget", "sg_patience", "sg_review"] + ABLATIONS
TABLE_POLICIES = {
    "shiftguard",
    "sg_budget",
    "sg_patience",
    "sg_review",
    "sg_learn",
    *ABLATIONS,
}  # decide with the decision table
MATCHED = {"drift_only_m", "drift_gate_m", "periodic_m", "shadow_m"}  # label rate matched to shiftguard
COUNT_KEYS = [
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
    "voi_skips",
    "review_widenings",
    "shadow_trials",
    "artifact_blocks",
    "patience_skips",  # Amendment 2: investigations sg_patience did not re-open
    "ddm_alarms",  # Amendment 3: drift-level alarms of the DDM detector
]
# whether the scenario's change actually lowers accuracy is measured, not assumed:
# a retrain is "unnecessary" when the oracle accuracy of the deployed model had not dropped.


def base_policy(policy: str) -> str:
    return policy[:-2] if policy in MATCHED else policy


@dataclass
class World:
    """Everything fixed for one seed: features, splits, initial champion, drift monitor."""

    F: dict  # variant -> [N, d]
    y: np.ndarray
    idx: dict  # split -> indices (train, val_cal, val_gate, test, stream)
    champion: object
    monitor: DriftMonitor
    p: dict
    pools: dict = field(default_factory=dict)  # stream pool name -> indices
    oracle_rows: dict = field(default_factory=dict)  # oracle key -> (feature key, test indices)
    external: bool = False
    nn_monitor: NNDriftMonitor | None = None  # Amendment 6: second drift test (detector ks_or_nn)

    @property
    def golden(self) -> tuple:
        """Golden-gate images: clean, labelled, never used to fit, calibrate or threshold."""
        return self.F["clean"][self.idx["val_gate"]], self.y[self.idx["val_gate"]]

    @property
    def calibration(self) -> tuple:
        return self.F["clean"][self.idx["val_cal"]], self.y[self.idx["val_cal"]]

    def oracle(self, key: str) -> tuple:
        fk, rows = self.oracle_rows.get(key, (key, self.idx["test"]))
        return self.F[fk][rows], self.y[rows % len(self.y)]  # Amendment 8: row N + i is image i, shifted


def scenario_plan(name: str, t: int, cfg: dict) -> dict:
    after = t >= cfg["change_at"]
    variant, pool, oracle = "clean", "stream", None
    if after and name == "lighting":
        variant = "lighting"
    if after and name in ("blur", "contaminated", "failed_update"):
        variant = "blur"
    if after and name in ("heavy_blur", "noise", *NEW_FAMILY_SCENARIOS):
        variant = name
    if name in EXTERNAL_SCENARIOS:  # real photographs: the pool changes, not a transform
        pool = "shifted" if (after and name != "ext_stable") else "regular"
        oracle = pool
    rate = cfg["high_defect_rate"] if (after and name == "prevalence") else cfg["base_defect_rate"]
    share = 0.0
    if name in A8_SCENARIOS or name in A8_EXTERNAL_SCENARIOS:  # Amendment 8: slow or partial change
        if after:
            ramp = min(1.0, (t - cfg["change_at"] + 1) / GRADUAL_BATCHES)
            share = ramp if name.startswith(("gradual", "ext_gradual")) else PARTIAL_SHARE
        if name in A8_EXTERNAL_SCENARIOS:
            pool = oracle = "regular"
        if share > 0:
            if name in A8_EXTERNAL_SCENARIOS:
                pool, oracle = "mix", f"mixext_{share:.4f}"
            else:
                v = name.split("_", 1)[1]
                variant, oracle = f"cat_{v}", f"mix_{v}_{share:.4f}"
    return {
        "variant": variant,
        "oracle": oracle or variant,
        "pool": pool,
        "rate": rate,
        "contaminate": after and name in ("contaminated", "real_lighting_contaminated"),
        "share": share,
    }


def _image_coin(world: World, seed: int) -> np.ndarray:
    """Amendment 8: one fixed uniform number per image and seed; an image belongs to the shifted
    share s when its number is below s (so a partial change always hits the same images)."""
    return np.random.default_rng([808, seed]).random(len(world.y))


def _register_mixture(world: World, plan: dict, seed: int) -> None:
    """Amendment 8: features and oracle rows for a batch that mixes shifted and unshifted images.
    Transform worlds stack [clean; shifted] under the key cat_<variant> (shifted image i is row
    N + i); the oracle scores the TEST split with the same per-image share. External worlds score
    regular test photographs plus a share s of the shifted ones."""
    if plan["oracle"] in world.oracle_rows:
        return
    u, n_img, s = _image_coin(world, seed), len(world.y), plan["share"]
    if plan["pool"] == "mix":
        reg, shf = world.oracle_rows["regular"][1], world.oracle_rows["shifted"][1]
        rows = np.sort(np.concatenate([reg[u[reg] >= s], shf[u[shf] < s]]))
        world.oracle_rows[plan["oracle"]] = ("clean", rows)
        return
    key, v = plan["variant"], plan["variant"][len("cat_") :]
    if key not in world.F:
        world.F[key] = np.concatenate([world.F["clean"], world.F[v]])
    test = world.idx["test"]
    world.oracle_rows[plan["oracle"]] = (key, np.where(u[test] < s, test + n_img, test))


class _Cycler:
    """Draws WITHOUT replacement from a pool; only when the pool is used up does it start a new
    random pass (Amendment 1, fix 4). Reuse is reported as `distinct_image_share`."""

    def __init__(self, items: np.ndarray, rng):
        self.items, self.rng, self.queue = np.asarray(items), rng, []

    def take(self, n: int) -> list:
        out = []
        while len(out) < n:
            if not self.queue:
                if len(self.items) == 0:
                    raise ValueError("empty stream pool")
                self.queue = list(self.rng.permutation(self.items))
            out.append(self.queue.pop())
        return out


def make_stream(world: World, scenario: str, seed: int) -> list[dict]:
    """Pre-draw the batches so every policy sees exactly the same images and label coins."""
    cfg = world.p["stream"]
    rng = np.random.default_rng(10_000 * seed + SCENARIO_INDEX[scenario])
    pools = world.pools or {"stream": world.idx["stream"]}
    draw = {}
    for name, pool in pools.items():
        draw[(name, 1)] = _Cycler(pool[world.y[pool] == 1], rng)
        draw[(name, 0)] = _Cycler(pool[world.y[pool] == 0], rng)
    batches = []
    for t in range(cfg["n_batches"]):
        plan = scenario_plan(scenario, t, cfg)
        n_def = int(rng.binomial(cfg["batch_size"], plan["rate"]))
        if plan["pool"] == "mix":  # Amendment 8, external worlds: each slot shifted with prob. share
            mix = np.random.default_rng([809, seed, SCENARIO_INDEX[scenario], t])
            labels = [1] * n_def + [0] * (cfg["batch_size"] - n_def)
            picks = ["shifted" if mix.random() < plan["share"] else "regular" for _ in labels]
            items = np.array([draw[(pl, lab)].take(1)[0] for pl, lab in zip(picks, labels, strict=True)], dtype=int)
        else:
            items = np.array(
                draw[(plan["pool"], 1)].take(n_def) + draw[(plan["pool"], 0)].take(cfg["batch_size"] - n_def),
                dtype=int,
            )
        if plan["share"] > 0:
            _register_mixture(world, plan, seed)
            if plan["pool"] != "mix":  # transform worlds: images in the shifted share read row N + i
                items = np.where(_image_coin(world, seed)[items] < plan["share"], items + len(world.y), items)
        items = rng.permutation(items)
        y_items = world.y[items % len(world.y)]
        flip = (rng.random(len(items)) < cfg["contamination"]) & plan["contaminate"]
        batches.append(
            {
                **plan,
                "items": items,
                "label_coin": rng.random(len(items)),
                "y_true": y_items,
                "y_feedback": np.where(flip, 1 - y_items, y_items),
            }
        )
    return batches


def oracle_ba(model, world: World, key: str) -> float:
    """Balanced accuracy on the held-out TEST split under the batch's conditions (scoring only)."""
    X, y = world.oracle(key)
    return float(balanced_accuracy_score(y, model.proba(X) >= model.threshold))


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
    world: World,
    stream: list[dict],
    scenario: str,
    policy: str,
    seed: int,
    on_event=None,
    label_rate: float | None = None,
    periodic_every: int | None = None,
) -> tuple[dict, list]:
    """Replay one stream under one policy. `on_event(kind, t, model, info)` lets the registry
    stage mirror promotions, blocks and rollbacks into the MLflow Model Registry.

    label_rate: share of each batch that gets a verified label (default stream.label_rate; the
    label-budget-matched baselines pass a higher rate). periodic_every: K for `periodic`."""
    emit = on_event or (lambda *a: None)
    name = policy
    free = policy in FREE  # Amendment 10: no verified labels are bought
    policy = FREE.get(policy, policy)
    chow = policy in COST_AWARE or policy in LEARNING  # Amendment 8: cost-aware abstention
    learn = policy in LEARNING  # Amendment 9: reviewed images become labels; cost gate
    policy = LEARNING.get(policy, COST_AWARE.get(policy, policy))
    p = world.p
    a9 = p.get("amendment9", {})
    cfg, ccfg = p["stream"], p["controller"]
    costs, bcfg = p["costs"], p["budget_rule"]
    kind = base_policy(policy)

    def gate_cfg(t: int) -> dict:
        """The gate's settings; the shipped update check (gate.mode update_check) also needs the prices,
        the batch size and the batches left."""
        g = ccfg["gate"]
        if g.get("mode") != "update_check":
            return g
        e = costs["decision_error"]
        prices = {
            "miss": 1.0,
            "false_alarm": 1.0,
            "label": costs["verified_label"] / e,
            "harmful_update": costs["harmful_update"] / e,
        }
        return {**g, "prices": prices, "items_per_period": cfg["batch_size"], "periods_left": cfg["n_batches"] - t}

    def served_items(t: int):
        """The coming batches' items and QA labels, when the gate checks on the period about to be served
        and their labels come back in time (gate.check_on served or auto, served_label_delay 0); else None,
        and the gate falls back to the held-out recent labels (the period just past)."""
        g = ccfg["gate"]
        if g.get("mode") != "update_check" or g.get("check_on", "past") == "past":
            return None
        if g.get("served_label_delay", cfg["label_delay"]) > 0 or t + 1 >= len(stream):
            return None
        nxt = stream[t + 1 : t + 1 + int(g.get("served_batches", 1))]
        Xn = np.concatenate([world.F[c["variant"]][c["items"]] for c in nxt])
        yn = np.concatenate([c["y_feedback"] for c in nxt])
        return Xn, yn

    base_label_rate = cfg["label_rate"] if label_rate is None else label_rate
    a10 = p.get("amendment10", {})
    cost_only = name in ("sg_cost", "sg_cost_lean", "sg_lean")
    if name == "sg_lean" and label_rate is None:
        a11 = p["amendment11"]
        base_label_rate = a11["label_rate"]
        scale = cfg["label_rate"] / base_label_rate
        ccfg = {**ccfg, "perf_window": int(round(ccfg["perf_window"] * scale))}
    demand = name == "sg_demand"
    episode_investigated = False
    if name == "sg_cost_lean" and label_rate is None:
        base_label_rate = a10["lean_label_rate"]
    if free or demand:
        base_label_rate = 0.0
    K = periodic_every or p.get("baselines", {}).get("periodic_every", 6)
    shadow_batches = p["baselines"]["shadow_batches"]
    champ = copy.copy(world.champion)
    if policy == "sg_no_abstain":
        champ.margin = 0.0
    review_ratio = p["costs"]["reviewed_item"] / p["costs"]["decision_error"] if chow else None
    if chow:
        champ.review_cost_ratio = review_ratio
    margin0 = champ.margin
    c_ref = None  # Amendment 9 (sg_learn): the cost per image the deployed model is expected to run at
    if learn:
        c_ref = C.cost_per_item(champ, world.golden[0], *world.golden, costs)
    e_ref = C.expected_cost(champ, world.golden[0], costs) if free else None  # Amendment 10
    previous = None  # last approved champion, for rollback
    promoted_at, last_retrain, version = None, -(10**9), 1
    label_boost_until = -1
    last_investigation, quiet_since = None, False  # sg_patience (Amendment 2)
    dcfg = p.get("ddm", {"warning": 2.0, "drift": 3.0, "min_samples": 30})
    ddm = {"n": 0, "err": 0, "pmin": np.inf, "smin": np.inf}  # Amendment 3: DDM detector state
    shadow = None  # active shadow trial: {"cand", "deployed", "start", "noise", "t0"}
    fault_injected, fault_start, recovery = False, None, None
    is_failed_update = scenario in ("failed_update", "real_lighting_failed_update")
    labelled: list[tuple[int, int, int]] = []  # (batch, item, feedback label)
    reviewed_labels: list[tuple[int, int, int]] = []  # Amendment 9: labels that came with a review
    log, counts = [], dict.fromkeys(COUNT_KEYS, 0)
    auto_err = rev = n = tp_auto = defects = defects_rev = fp_auto = normals = 0
    base_rev = max(champ.baseline.get("review_rate", 0.1), 0.02)
    tr = world.idx["train"]
    base_rate = float(world.y[tr].mean())
    golden = world.golden
    clean_key = "regular" if world.external else "clean"
    clean_oracle = oracle_ba(champ, world, clean_key)
    n_train = len(tr)
    gated = kind not in ("drift_only", "sg_no_gate", "ddm")
    has_rollback = policy in TABLE_POLICIES and policy != "sg_no_rollback"
    checks_labels = policy in TABLE_POLICIES and policy != "sg_no_label_check"
    n_img = len(world.y)  # Amendment 8 mixtures index shifted image i as row N + i: same image, same group
    distinct = len({int(i) % n_img for b in stream for i in b["items"]}) / sum(len(b["items"]) for b in stream)

    def noise_fit(X, y):  # trusted training images weight 1, verified feedback weight 3 (as in retraining)
        w = np.r_[np.ones(n_train), np.full(len(y) - n_train, 3.0)]
        return fit_head(X, y, p["model"]["pca_components"], p["model"]["C"], seed, sample_weight=w)

    # Amendment 9 (learning policies only): the label check measures EXCESS disagreement, i.e. the
    # cross-validated disagreement of the feedback minus the same measure on trusted labelled images
    # (the clean calibration split), so a task that is simply hard is not mistaken for a bad QA feed.
    # Every other policy keeps base_noise = 0 (unchanged).
    base_noise = 0.0
    if learn:
        Xc0, yc0 = world.calibration
        base_noise = C.feedback_noise(world.F["clean"][tr], world.y[tr], Xc0, yc0, noise_fit, seed=seed)
        base_noise = float(base_noise) if np.isfinite(base_noise) else 0.0

    def recent_noise(arrived, t):
        rw = [(bt, i, lab) for bt, i, lab in arrived if bt > t - cfg["label_delay"] - ccfg["perf_window"]]
        if not rw:
            return float("nan")
        Xn = np.stack([world.F[stream[bt]["variant"]][i] for bt, i, _ in rw])
        yn = np.array([lab for *_, lab in rw])
        gn = np.array([i % n_img for _, i, _ in rw])
        return C.feedback_noise(world.F["clean"][tr], world.y[tr], Xn, yn, noise_fit, seed=seed, groups=gn) - base_noise

    def train_candidate(arrived, t, with_holdout: bool):
        """Amendment 1 recipe: 20% of the recent verified IMAGES calibrate the candidate together
        with the clean calibration half of validation; gated policies hold out another 40% of
        recent images for the gate; the rest (plus the clean training split) fit the head. The
        golden-gate half of validation is never used to fit, calibrate or threshold."""
        rng = np.random.default_rng(seed * 997 + t)
        fb = arrived[-400:]
        Xf = np.stack([world.F[stream[bt]["variant"]][i] for bt, i, _ in fb])
        yf = np.array([lab for *_, lab in fb])
        items_f = np.array([i % n_img for _, i, _ in fb])
        recent_fb = np.array([bt > t - cfg["label_delay"] - 2 * ccfg["perf_window"] for bt, *_ in fb])
        recent_items = np.unique(items_f[recent_fb])
        u = rng.random(len(recent_items))
        in_cal = np.isin(items_f, recent_items[u < 0.2])
        in_hold = np.isin(items_f, recent_items[(u >= 0.2) & (u < 0.6)]) if with_holdout else np.zeros(len(fb), bool)
        cal_rows, hold = recent_fb & in_cal, recent_fb & in_hold
        train_rows = ~in_cal & ~in_hold
        Xtr = np.concatenate([world.F["clean"][tr], Xf[train_rows]])
        ytr = np.concatenate([world.y[tr], yf[train_rows]])
        w = np.concatenate([np.ones(len(tr)), np.full(train_rows.sum(), 3.0)])
        if learn and arrived_rev:  # Amendment 9: reviewed images fit the head (never calibrate or gate)
            held = set(items_f[in_cal | in_hold].tolist())
            rv = [(bt, i, lab) for bt, i, lab in arrived_rev[-400:] if i % n_img not in held]
            if rv:
                Xtr = np.concatenate([Xtr, np.stack([world.F[stream[bt]["variant"]][i] for bt, i, _ in rv])])
                ytr = np.concatenate([ytr, np.array([lab for *_, lab in rv])])
                w = np.concatenate([w, np.full(len(rv), 3.0)])
        Xc, yc = world.calibration
        cand = calibrated_deployable(
            Xtr,
            ytr,
            np.concatenate([Xc, Xf[cal_rows]]),
            np.concatenate([yc, yf[cal_rows]]),
            champ.backbone,
            p["model"],
            seed,
            f"v{version + 1}",
            review_rate=0.0 if policy == "sg_no_abstain" else None,
            sample_weight=w,
            X_base=golden[0],
            y_base=golden[1],
        )
        return cand, (Xf[hold], yf[hold])

    post_change_oracle = []

    rl = p.get("review_limits")  # outside-review stress test (exploratory); None: unlimited, perfect review
    rev_err = rev_fn = auto_fn = 0
    for t, b in enumerate(stream):
        X = world.F[b["variant"]][b["items"]]
        prob = champ.proba(X)
        dec = champ.decide(prob)
        y = b["y_true"]
        if rl is not None and rl.get("capacity", 1.0) < 1.0:
            # at most `capacity` of each batch can be reviewed: keep the most uncertain, decide the rest
            cap = int(np.floor(rl["capacity"] * len(y)))
            ri = np.nonzero(dec == "review")[0]
            if len(ri) > cap:
                order = ri[np.argsort(np.abs(prob[ri] - champ.threshold))]
                spill = order[cap:]
                dec = dec.copy()
                dec[spill] = np.where(prob[spill] >= champ.threshold, "defect", "normal")
        auto = dec != "review"
        pred = dec == "defect"
        auto_err += int((auto & (pred != y.astype(bool))).sum())
        auto_fn += int((auto & ~pred & (y == 1)).sum())
        if rl is not None and rl.get("reviewer_accuracy", 1.0) < 1.0:
            wrong = np.random.default_rng([seed, t, 7071]).random(len(y)) > rl["reviewer_accuracy"]
            rev_err += int((~auto & wrong).sum())
            rev_fn += int((~auto & wrong & (y == 1)).sum())
        rev += int((~auto).sum())
        n += len(y)
        tp_auto += int((auto & pred & (y == 1)).sum())
        defects += int((y == 1).sum())
        defects_rev += int((~auto & (y == 1)).sum())
        fp_auto += int((auto & pred & (y == 0)).sum())
        normals += int((y == 0).sum())
        cur_oracle = oracle_ba(champ, world, b["oracle"])
        if t >= cfg["change_at"]:
            post_change_oracle.append(cur_oracle)

        # verified labels: a share of each batch, arriving label_delay batches later
        boosted = t <= label_boost_until and (demand or policy not in ("sg_no_investigate", "sg_review", "sg_learn"))
        rate = 0.0 if free else (1.0 if boosted else base_label_rate)
        for j in np.nonzero(b["label_coin"] < rate)[0]:
            labelled.append((t, int(b["items"][j]), int(b["y_feedback"][j])))
            counts["verified_labels"] += 1  # human QA cost: INVESTIGATE buys extra labels
        if learn:
            # Amendment 9: a reviewed image comes back with the reviewer's label (the same QA feed,
            # so it is flipped in the contaminated streams too), after the same delay. It is only
            # ever used to FIT a candidate: every check, calibration and gate uses the random
            # verified labels, because reviewed images are the hard ones (a biased sample).
            for j in np.nonzero((dec == "review") & (b["label_coin"] >= rate))[0]:
                # Amendment 10 (free variants): reviewed images are the ONLY labels, so they feed
                # every check, calibration and gate that used the verified labels
                (labelled if free else reviewed_labels).append((t, int(b["items"][j]), int(b["y_feedback"][j])))
            counts["review_labels"] = len(reviewed_labels) + (len(labelled) if free else 0)
        arrived = [(bt, i, lab) for bt, i, lab in labelled if bt <= t - cfg["label_delay"]]
        arrived_rev = [(bt, i, lab) for bt, i, lab in reviewed_labels if bt <= t - cfg["label_delay"]]
        ddm_drift = False
        if kind in ("ddm", "ddm_gate"):
            # DDM (Gama et al. 2004): error rate p and s = sqrt(p(1-p)/n) of the deployed model on
            # the verified labels that arrive this batch, in arrival order; drift when
            # p + s > p_min + 3 s_min (after `min_samples` labels). The detector restarts after a
            # retrain attempt, as in the original method.
            new = [(bt, i, lab) for bt, i, lab in labelled if bt == t - cfg["label_delay"]]
            if new:
                Xd = np.stack([world.F[stream[bt]["variant"]][i] for bt, i, _ in new])
                wrong = (champ.proba(Xd) >= champ.threshold).astype(int) != np.array([lab for *_, lab in new])
                for e in wrong:
                    ddm["n"] += 1
                    ddm["err"] += int(e)
                    pd_ = ddm["err"] / ddm["n"]
                    sd = np.sqrt(pd_ * (1 - pd_) / ddm["n"])
                    if ddm["n"] < dcfg["min_samples"]:
                        continue
                    if pd_ + sd < ddm["pmin"] + ddm["smin"]:
                        ddm["pmin"], ddm["smin"] = pd_, sd
                    if pd_ + sd > ddm["pmin"] + dcfg["drift"] * ddm["smin"]:
                        ddm_drift = True

        # ---------------------------------------------------------- signals
        s = C.Signals()
        recent = stream[max(0, t - ccfg["drift_window"] + 1) : t + 1]
        Xr = np.concatenate([world.F[b2["variant"]][b2["items"]] for b2 in recent])
        dr = world.monitor.check(Xr)
        s.input_drift, s.drift_share = dr["drift"], dr["drift_share"]
        nn = None
        if world.nn_monitor is not None:  # Amendment 6: input drift = K-S rule OR nearest-neighbour rule
            nn = world.nn_monitor.check_items(world.F, [(b2["variant"], b2["items"]) for b2 in recent])
            s.input_drift = s.input_drift or nn["drift"]
        # uncertainty is measured with the ORIGINAL review band (unc_review widens the live one)
        s.uncertainty_high = bool(
            (np.abs(prob - champ.threshold) < margin0).mean() >= ccfg["uncertainty_ratio"] * base_rev
            and policy != "sg_no_abstain"
        )
        window = [(bt, i, lab) for bt, i, lab in arrived if bt > t - cfg["label_delay"] - ccfg["perf_window"]]
        if window:
            Xw = np.stack([world.F[stream[bt]["variant"]][i] for bt, i, _ in window])
            yw = np.array([lab for *_, lab in window])
            gw = np.array([i % n_img for _, i, _ in window])  # image ids: the same image can recur in the stream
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
        if not (s.input_drift or s.uncertainty_high):
            quiet_since = True  # the drift signal went quiet: a later alarm is a new episode
        if s.perf_degraded and not in_cooldown and checks_labels:
            # Are the labels that triggered the alarm themselves trustworthy? (recent window only)
            s.label_noise = (
                C.feedback_noise(world.F["clean"][tr], world.y[tr], Xw, yw, noise_fit, seed=seed, groups=gw)
                - base_noise
            )
            s.label_noise_high = C.noise_too_high(s.label_noise, ccfg["gate"]["max_feedback_noise"])
        if promoted_at is not None and previous is not None and has_rollback:
            since = [(bt, i, lab) for bt, i, lab in arrived if bt >= promoted_at]
            if t - promoted_at <= ccfg["watch_batches"] + cfg["label_delay"] and len(since) >= ccfg["min_labels"] // 2:
                Xs = np.stack([world.F[stream[bt]["variant"]][i] for bt, i, _ in since])
                ys = np.array([lab for *_, lab in since])
                if 0 < ys.sum() < len(ys):
                    ba_new = balanced_accuracy_score(ys, champ.proba(Xs) >= champ.threshold)
                    ba_old = balanced_accuracy_score(ys, previous.proba(Xs) >= previous.threshold)
                    s.watch_regression = bool(ba_new < ba_old - 0.05)

        # ---------------------------------------------------------- decide
        voi = None
        if kind in ("static", "unc_review"):
            rule, action = "-", C.CONTINUE
        elif kind in ("drift_only", "drift_gate"):
            rule, action = ("D1", C.RETRAIN) if (s.input_drift and not in_cooldown) else ("D2", C.CONTINUE)
        elif kind in ("ddm", "ddm_gate"):
            rule, action = ("M1", C.RETRAIN) if (ddm_drift and not in_cooldown) else ("M2", C.CONTINUE)
            if ddm_drift:
                counts["ddm_alarms"] += 1
                ddm.update(n=0, err=0, pmin=np.inf, smin=np.inf)
        elif kind == "periodic":
            rule, action = ("P1", C.RETRAIN) if (t + 1) % K == 0 else ("P2", C.CONTINUE)
        elif kind == "shadow":
            start = shadow is None and s.input_drift and not in_cooldown
            rule, action = ("S1", "shadow_start") if start else ("S2", C.CONTINUE)
        else:
            if policy == "sg_no_prevalence_rule":
                s.prevalence_shift = False  # rule R4 removed; everything else unchanged
            rule, action = C.decide(s, in_cooldown)
            if policy == "sg_budget" and action == C.INVESTIGATE:
                # value of information: is the expected error increase worth the extra labels?
                delta = expected_error(champ, champ.proba(Xr)) - champ.baseline["expected_error"]
                extra = (1.0 - base_label_rate) * cfg["batch_size"] * bcfg["investigate_batches"]
                voi = {"expected_error_increase": float(delta), "extra_labels": float(extra)}
                if delta * bcfg["horizon_items"] * costs["decision_error"] < costs["verified_label"] * extra:
                    rule, action = "R5b", C.CONTINUE
                    counts["voi_skips"] += 1
            if policy == "sg_learn" and free:
                # Amendment 10 (sg_free): no random labels, so the label-based rules R2-R5 and R7 are
                # not used. R1 (rollback) stays; rule R8 (label-free cost trigger) retrains when the
                # deployed model's own expected cost per image under the rule (from its calibrated
                # probabilities on recent unlabelled inputs) exceeds its reference level by more than
                # a retrain is worth over the payback horizon.
                if s.watch_regression:
                    rule, action = "R1", C.ROLLBACK
                else:
                    rule, action = "R6", C.CONTINUE
                    live_e = C.expected_cost(champ, Xr, costs)
                    if (
                        not in_cooldown
                        and (live_e - e_ref) * a10.get("horizon_items", bcfg["horizon_items"])
                        > costs["unnecessary_retrain"]
                    ):
                        rule, action = "R8", C.RETRAIN
                        counts["cost_triggers"] = counts.get("cost_triggers", 0) + 1
            if demand:
                # Amendment 10 (sg_demand): the label-based rules R2-R5 are not used; labels are
                # bought only to investigate a drift episode once and to watch a promotion
                if not s.input_drift:
                    episode_investigated = False
                if s.watch_regression:
                    rule, action = "R1", C.ROLLBACK
                elif s.input_drift and not episode_investigated and t > label_boost_until:
                    rule, action = "R5d", C.INVESTIGATE
                    episode_investigated = True
                else:
                    rule, action = "R6", C.CONTINUE
            if cost_only and action == C.RETRAIN:  # Amendment 10: the accuracy alarm alone never retrains
                rule, action = "R3c", C.CONTINUE
            if policy == "sg_learn" and free:
                pass
            elif policy == "sg_learn" and action in (C.CONTINUE, C.INVESTIGATE) and not in_cooldown and window:
                # Amendment 9, rule R7 (cost trigger): retrain when the deployed model now runs so
                # far above its expected cost per image that the excess, over the payback horizon
                # already declared for the budget rule, would pay for a retrain.
                if len(yw) >= ccfg["min_labels"]:
                    live = C.cost_per_item(champ, Xr, Xw, yw, costs)
                    if (live - c_ref) * bcfg["horizon_items"] > costs["unnecessary_retrain"]:
                        rule, action = "R7", C.RETRAIN
                        counts["cost_triggers"] = counts.get("cost_triggers", 0) + 1
            if policy == "sg_patience" and action == C.INVESTIGATE:
                # Amendment 2: one investigation per drift episode, re-opened at most every
                # `reinvestigate_after` batches while the same episode lasts
                wait = p["patience"]["reinvestigate_after"]
                if last_investigation is not None and t - last_investigation < wait and not quiet_since:
                    rule, action = "R5p", C.CONTINUE
                    counts["patience_skips"] += 1

        # uncertainty-triggered review: widen the review band while drift / uncertainty is flagged
        if kind == "unc_review":
            if s.input_drift or s.uncertainty_high:
                target = min(1.0, p["baselines"]["review_widen"] * base_rev)
                pr = champ.proba(Xr)
                champ.margin = max(margin0, float(np.quantile(np.abs(pr - champ.threshold), target)))
                counts["review_widenings"] += 1
            else:
                champ.margin = margin0
        if policy == "sg_review":
            # Amendment 3: R5 no longer buys extra verified labels; while drift or high uncertainty
            # is flagged, the live review band is widened exactly as for unc_review (same
            # review_widen, no new parameter). The deployed model's own band is restored otherwise.
            own = champ.__dict__.setdefault("own_margin", champ.margin)
            if s.input_drift or s.uncertainty_high:
                target = min(1.0, p["baselines"]["review_widen"] * base_rev)
                pr = champ.proba(Xr)
                champ.margin = max(own, float(np.quantile(np.abs(pr - champ.threshold), target)))
                counts["review_widenings"] += 1
            else:
                champ.margin = own

        def promote(cand, deployed, gate_info, t=t, b=b, cur_oracle=cur_oracle):
            nonlocal previous, champ, promoted_at, version, label_boost_until
            if oracle_ba(deployed, world, b["oracle"]) < cur_oracle - 0.02:
                counts["harmful_updates"] += 1
            if chow:
                cand.review_cost_ratio = deployed.review_cost_ratio = review_ratio
            previous, champ, promoted_at = champ, deployed, t + 1
            if demand:  # Amendment 10: buy labels to watch the new model (rollback rule R1)
                label_boost_until = t + ccfg["watch_batches"]
            version += 1
            counts["promotions"] += 1
            emit("promote", t, cand, {"gate": gate_info, "deployed": deployed.version})

        gate_info = None
        if action == C.INVESTIGATE:
            counts["investigations"] += 1
            label_boost_until = t + bcfg["investigate_batches"]
            last_investigation, quiet_since = t, False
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
        elif action == "shadow_start" and len(arrived) >= ccfg["min_labels"]:
            counts["retrains"] += 1
            counts["shadow_trials"] += 1
            last_retrain = t
            if cur_oracle >= clean_oracle - 0.05:
                counts["unnecessary_retrains"] += 1
            cand, _ = train_candidate(arrived, t, with_holdout=False)
            deployed = cand
            if is_failed_update and not fault_injected:  # shadow runs the real serving artifact
                deployed, fault_injected, fault_start = Faulty(cand), True, t
            shadow = {"cand": cand, "deployed": deployed, "start": t + 1, "noise": recent_noise(arrived, t)}
        elif action == C.RETRAIN and len(arrived) >= ccfg["min_labels"]:
            counts["retrains"] += 1
            last_retrain = t
            if cur_oracle >= clean_oracle - 0.05:
                counts["unnecessary_retrains"] += 1
            cand, holdout = train_candidate(arrived, t, with_holdout=gated)
            if gated:
                if s.label_noise is None:  # label check not run by the table: the gate estimates it
                    s.label_noise = recent_noise(arrived, t)
                if learn:  # Amendment 9: the candidate is judged with the rule it would serve with
                    cand.review_cost_ratio = review_ratio
                    gate_info = C.cost_gate(
                        champ, cand, golden, holdout, Xr, s.label_noise, ccfg["gate"], costs, a9["min_cost_gain"]
                    )
                    if policy == "sg_learn" and free:  # Amendment 10: reference = what the deployed model now expects
                        e_ref = C.expected_cost(cand if gate_info["passed"] else champ, Xr, costs)
                    elif policy == "sg_learn":  # the new reference level: what the deployed model now runs at
                        v = gate_info["values"]
                        c_ref = v["cost_candidate"] if gate_info["passed"] else v["cost_champion"]
                        if not np.isfinite(c_ref):
                            c_ref = C.cost_per_item(champ, world.golden[0], *world.golden, costs)
                else:
                    g, coming = gate_cfg(t), served_items(t)
                    if coming is not None:  # the shipped system: check on the batches about to be served
                        gate_info = C.gate(champ, cand, golden, coming, s.label_noise, {**g, "checked_on": "served"})
                        counts["verified_labels"] += int(gate_info["values"]["update_check"]["labelled"])
                    else:
                        gate_info = C.gate(champ, cand, golden, holdout, s.label_noise, g)
            if not gated or gate_info["passed"]:
                deployed = cand
                if is_failed_update and not fault_injected:
                    deployed, fault_injected, fault_start = Faulty(cand), True, t
                parity = None
                if gated and policy != "sg_no_artifact_check":
                    parity = C.artifact_parity(cand, deployed, golden[0], ccfg["gate"]["artifact_min_agreement"])
                if parity is not None and not parity["passed"]:
                    counts["blocked"] += 1
                    counts["artifact_blocks"] += 1
                    if isinstance(deployed, Faulty) and recovery is None:
                        recovery = 0  # caught before it served a single batch
                    emit("block", t, cand, {"gate": gate_info, "artifact": parity})
                else:
                    promote(cand, deployed, gate_info)
            else:
                counts["blocked"] += 1
                emit("block", t, cand, {"gate": gate_info})

        # shadow deployment: judge the candidate on the verified labels of its shadow period
        if shadow is not None and t >= shadow["start"]:
            since = [(bt, i, lab) for bt, i, lab in arrived if bt >= shadow["start"]]
            elapsed = t - shadow["start"] + 1
            ys = np.array([lab for *_, lab in since]) if since else np.array([])
            ready = elapsed >= shadow_batches and len(since) >= ccfg["min_labels"] // 2 and 0 < ys.sum() < len(ys)
            if ready:
                Xs = np.stack([world.F[stream[bt]["variant"]][i] for bt, i, _ in since])
                gate_info = C.gate(champ, shadow["deployed"], golden, (Xs, ys), shadow["noise"], gate_cfg(t))
                if gate_info["passed"]:
                    promote(shadow["cand"], shadow["deployed"], gate_info)
                else:
                    counts["blocked"] += 1
                    emit("block", t, shadow["cand"], {"gate": gate_info})
                shadow = None
            elif elapsed >= shadow_batches + cfg["label_delay"] + 4:  # never got enough labels
                counts["blocked"] += 1
                shadow = None
        if fault_injected and recovery is None and not isinstance(champ, Faulty):
            recovery = t - fault_start

        log.append(
            {
                "t": t,
                "variant": b["variant"],
                "oracle_key": b["oracle"],
                "defect_rate": float(b["y_true"].mean()),
                "rule": rule,
                "action": action,
                "model": champ.version,
                "oracle_ba": cur_oracle,
                "batch_review_rate": float((dec == "review").mean()),
                "gate": gate_info,
                "voi": voi,
                **{k: v for k, v in s.as_dict().items()},
                **({"ks_drift": dr["drift"], "nn_drift": nn["drift"], "nn_p": nn["nn_p"]} if nn else {}),
            }
        )

    if fault_injected and recovery is None:
        recovery = len(stream) - fault_start
    out = {
        "seed": seed,
        "scenario": scenario,
        "policy": name,
        "decision_errors": auto_err,
        "reviewed_items": rev,
        **(
            {"review_errors": rev_err, "auto_missed_defects": auto_fn, "review_missed_defects": rev_fn}
            if rl is not None
            else {}
        ),
        "system_recall": (tp_auto + defects_rev) / max(defects, 1),
        "false_reject_rate": fp_auto / max(normals, 1),
        "review_coverage": rev / n,
        "post_change_oracle_ba": float(np.mean(post_change_oracle)) if post_change_oracle else np.nan,
        "recovery_batches": recovery if is_failed_update else np.nan,
        "label_rate": base_label_rate,
        "distinct_image_share": distinct,
        **counts,
    }
    out["operational_cost"] = operational_cost(out, costs)
    return out, log


def operational_cost(row, costs: dict, label_price: float | None = None, review_price: float | None = None) -> float:
    """The declared cost of Amendment 1 (params.yaml: costs)."""
    lp = costs["verified_label"] if label_price is None else label_price
    rp = costs["reviewed_item"] if review_price is None else review_price
    return float(
        costs["decision_error"] * row["decision_errors"]
        + costs["harmful_update"] * row["harmful_updates"]
        + costs["unnecessary_retrain"] * row["unnecessary_retrains"]
        + lp * row["verified_labels"]
        + rp * row["reviewed_items"]
    )


def _split_val(manifest: pd.DataFrame, val: np.ndarray, groups: np.ndarray, seed: int) -> tuple:
    """Amendment 1, fix 2: halve validation into a CALIBRATION half (Platt scaling, threshold,
    review band) and a GOLDEN-GATE half (baselines, golden check, release gate), stratified by
    category and label, near-duplicate groups kept whole."""
    from .data import make_splits

    sub = manifest.iloc[val].reset_index(drop=True)
    _, g = np.unique(groups[val], return_inverse=True)
    col = make_splits(sub, {"val_cal": 0.5, "val_gate": 0.5}, [seed], g, names=("val_cal", "val_gate"))
    a = col[f"seed_{seed}"].to_numpy()
    return val[a == "val_cal"], val[a == "val_gate"]


def _finish_world(F, y, idx, p, backbone, seed, **kw) -> World:
    # the same calibrated recipe as every retrained candidate (fit on train, calibrate and
    # threshold on val_cal, baselines on val_gate)
    champ = calibrated_deployable(
        F["clean"][idx["train"]],
        y[idx["train"]],
        F["clean"][idx["val_cal"]],
        y[idx["val_cal"]],
        backbone,
        p["model"],
        seed,
        "v1",
        X_base=F["clean"][idx["val_gate"]],
        y_base=y[idx["val_gate"]],
    )
    c = p["controller"]
    mon = DriftMonitor(c["drift_pcs"], c["drift_alpha"], c["drift_share"], seed).fit(F["clean"][idx["train"]])
    nn_mon = None
    if c.get("drift_detector", "ks") == "ks_or_nn":  # Amendment 6
        q = c["nn_drift"]
        sizes = [k * p["stream"]["batch_size"] for k in range(1, c["drift_window"] + 1)]
        nn_mon = NNDriftMonitor(q["alpha"], q["n_boot"], sizes, seed).fit(
            F["clean"][idx["train"]], F["clean"][idx["val_cal"]]
        )
    return World(F, y, idx, champ, mon, p, nn_monitor=nn_mon, **kw)


def build_world(p: dict, backbone: str, seed: int, categories: list[str] | None = None) -> World:
    """VisA world for one seed. `categories` restricts every split to those categories (used by
    the leave-one-category-out analysis)."""
    proc = path(p["data"]["processed_dir"], "x").parent
    man = pd.read_csv(proc / "manifest.csv")
    y = man["label"].to_numpy()
    col = f"seed_{seed}"
    splits = pd.read_csv(proc / "splits.csv")
    for extra in (
        "splits_amendment2.csv",
        "splits_amendment3.csv",
        "splits_amendment6.csv",
        "splits_amendment8.csv",
        "splits_amendment9.csv",
        "splits_amendment10.csv",
        "splits_amendment12.csv",
        "splits_amendment13.csv",
        "splits_amendment14.csv",
        "splits_amendment15.csv",
        "splits_amendment18.csv",
        "splits_amendment19.csv",
        "splits_amendment20.csv",
        "splits_amendment21.csv",
        "splits_amendment22.csv",
        "splits_amendment23.csv",
        "splits_amendment24.csv",
        "splits_amendment25.csv",
        "splits_system.csv",  # scripts/system_e2e.py: fresh seeds for the shipped system's check
    ):  # later seeds
        if col not in splits and (proc / extra).exists():
            splits = pd.read_csv(proc / extra)
    split = splits[col].to_numpy()
    gfile = proc / "groups.csv"
    groups = pd.read_csv(gfile)["group"].to_numpy() if gfile.exists() else np.arange(len(man))
    keep = man["category"].isin(categories).to_numpy() if categories else np.ones(len(man), bool)
    idx = {s: np.nonzero((split == s) & keep)[0] for s in ("train", "val", "test", "stream")}
    idx["val_cal"], idx["val_gate"] = _split_val(man, idx["val"], groups, seed)
    F = dict(np.load(path(p["features"]["dir"], f"{backbone}.npz")))
    return _finish_world(F, y, idx, p, backbone, seed)


def build_external_world(p: dict, seed: int, dataset: str = "mvtec2") -> World:
    """External world with a REAL shift: MVTec AD 2 lighting (Amendment 1) or Real-IAD camera
    position (Amendment 5, dataset="realiad").

    Scenes (one physical object, all its conditions) are split 40/15/15/30 like VisA, stratified
    by category and label. The champion, its calibration and golden-gate halves and the drift
    reference use the REFERENCE conditions only (the world before the change: regular lighting
    for MVTec AD 2, camera positions C1-C3 for Real-IAD). The stream draws reference photographs
    before the change and the other conditions after it; the oracle scores on test-split
    photographs under the same conditions."""
    from .data import make_splits

    cfg = p["external"][dataset]
    d = path(cfg["dir"], "x").parent
    man = pd.read_csv(d / "manifest.csv")
    X = np.load(d / "dinov2_vits14.npz")["features"]
    y = man["label"].to_numpy()
    _, groups = np.unique(man["scene"].to_numpy(), return_inverse=True)
    split = make_splits(man, p["data"]["fractions"], [seed], groups)[f"seed_{seed}"].to_numpy()
    regular = man["condition"].isin(cfg.get("reference_conditions", ["regular"])).to_numpy()
    idx = {s: np.nonzero((split == s) & regular)[0] for s in ("train", "val", "test")}
    idx["val_cal"], idx["val_gate"] = _split_val(man, idx["val"], groups, seed)
    idx["stream"] = np.nonzero(split == "stream")[0]
    pools = {
        "regular": np.nonzero((split == "stream") & regular)[0],
        "shifted": np.nonzero((split == "stream") & ~regular)[0],
    }
    oracle_rows = {
        "regular": ("clean", np.nonzero((split == "test") & regular)[0]),
        "shifted": ("clean", np.nonzero((split == "test") & ~regular)[0]),
    }
    return _finish_world(
        {"clean": X}, y, idx, p, "dinov2_vits14", seed, pools=pools, oracle_rows=oracle_rows, external=True
    )


def run_seed(
    p: dict,
    backbone: str,
    seed: int,
    scenarios: list[str] | None = None,
    policies: list[str] | None = None,
    categories: list[str] | None = None,
    external: bool | str = False,
) -> tuple[list, dict]:
    if external:  # True means MVTec AD 2 (Amendment 1); a string names the external dataset
        world = build_external_world(p, seed, external if isinstance(external, str) else "mvtec2")
    else:
        world = build_world(p, backbone, seed, categories)
    policies = policies or POLICIES
    K = p.get("baselines", {}).get("periodic_every", 6)
    n_items = p["stream"]["n_batches"] * p["stream"]["batch_size"]
    rows, traces = [], {}
    for scenario in scenarios or (EXTERNAL_SCENARIOS if external else SCENARIOS):
        stream = make_stream(world, scenario, seed)
        # shiftguard first: the label-budget-matched baselines get the label rate it ended up using
        order = ["shiftguard"] + [q for q in policies if q != "shiftguard"]
        if "shiftguard" not in policies and not MATCHED.intersection(policies):
            order = list(policies)  # Amendment 12: shiftguard only sets the matched label rate; skip it when unused
        matched_rate = None
        for policy in order:
            rate = None
            if policy in MATCHED:
                rate = min(1.0, matched_rate)
            out, log = run_policy(world, stream, scenario, policy, seed, label_rate=rate, periodic_every=K)
            if policy == "shiftguard":
                matched_rate = out["verified_labels"] / n_items
                if "shiftguard" not in policies:
                    continue
            if categories:
                out["categories"] = "+".join(categories)
            rows.append(out)
            traces[f"{seed}|{scenario}|{policy}"] = log
    return rows, traces


SUMMARY_COLS = [
    "operational_cost",
    "decision_errors",
    "reviewed_items",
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
    "voi_skips",
    "patience_skips",
    "label_rate",
    "distinct_image_share",
]


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    from scipy import stats

    rows = []
    for (sc, pol), g in df.groupby(["scenario", "policy"], sort=False):
        r = {"scenario": sc, "policy": pol, "n_seeds": len(g)}
        for c in SUMMARY_COLS:
            if c not in g:
                continue
            v = g[c].dropna().to_numpy(dtype=float)
            if len(v) == 0:
                continue
            h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
            r[c] = v.mean()
            r[c + "_ci95"] = h
        rows.append(r)
    return pd.DataFrame(rows)


def run_many(p: dict, backbone: str, seeds: list[int], n_jobs: int = 4, **kw) -> tuple[pd.DataFrame, dict]:
    from joblib import Parallel, delayed

    results = Parallel(n_jobs=min(len(seeds), n_jobs))(delayed(run_seed)(p, backbone, s, **kw) for s in seeds)
    rows, traces = [], {}
    for seed_rows, seed_traces in results:
        rows += seed_rows
        traces.update(seed_traces)
    return pd.DataFrame(rows), traces


def main() -> None:
    import argparse

    import mlflow

    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default=None)
    ap.add_argument("--external", action="store_true", help="MVTec AD 2 external evaluation (Amendment 1)")
    ap.add_argument(
        "--external-set", default="mvtec2", help="with --external: mvtec2 (Amendment 1) or realiad (Amendment 5)"
    )
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help="run only these seeds (sharding)")
    ap.add_argument("--scenarios", nargs="*", default=None, help="run only these scenarios (sharding)")
    ap.add_argument("--name", default=None, help="results sub-directory (default: stream or external)")
    ap.add_argument("--selected", default=None, help="frozen thresholds to load (default results/tuning/selected.json)")
    ap.add_argument(
        "--detector", default=None, choices=["ks", "ks_or_nn"], help="input-drift test (Amendment 6: ks_or_nn)"
    )
    args = ap.parse_args()
    sel = json.loads(path(args.selected).read_text()) if args.selected else None
    p = frozen_params(load_params(), sel)
    if args.detector:
        p["controller"]["drift_detector"] = args.detector
    ext = args.external_set if args.external else False
    if args.external:
        seeds = p["external"][ext].get("seeds", p["external"]["seeds"])
        backbone, name = "dinov2_vits14", "external"
    else:
        backbone, seeds, name = args.backbone or available_backbone(p), p["seeds"], "stream"
    if args.seeds:
        seeds = args.seeds
    name = args.name or name
    df, traces = run_many(p, backbone, seeds, external=ext, scenarios=args.scenarios)
    mlflow.set_tracking_uri(p["mlflow"]["tracking_uri"])
    mlflow.set_experiment(f"{name}-controller-{backbone}")
    with mlflow.start_run(run_name=f"{name}-seeds-{seeds[0]}-{seeds[-1]}"):
        mlflow.log_params({"backbone": backbone, "seeds": ",".join(map(str, seeds)), "policies": len(POLICIES)})
        for (sc, pol), g in df.groupby(["scenario", "policy"], sort=False):
            mlflow.log_metrics(
                {
                    f"{sc}.{pol}.{k}": float(g[k].mean())
                    for k in ("operational_cost", "decision_errors", "harmful_updates")
                }
            )
    out_dir = path("results", name, "x").parent
    (out_dir / "backbone.txt").write_text(backbone + "\n")
    df.to_csv(out_dir / f"{name}_runs.csv", index=False)
    summarise(df).to_csv(out_dir / f"{name}_summary.csv", index=False)
    (out_dir / f"{name}_traces.json").write_text(json.dumps(traces, default=_json))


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


def frozen_params(p: dict, selected: dict | None = None) -> dict:
    """params.yaml with the controller thresholds (and the periodic baseline's interval) selected
    by the `tune` stage, if it has run (or the `selected` dict given, e.g. by a LOCO fold)."""
    sel = path("results", "tuning", "selected.json")
    if selected is None and not sel.exists():
        return p
    q = copy.deepcopy(p)
    chosen = selected if selected is not None else json.loads(sel.read_text())
    if "periodic_every" in chosen:
        q.setdefault("baselines", {})["periodic_every"] = int(chosen["periodic_every"])
    for key, value in chosen["controller"].items():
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
            "extract-features workflow), or run notebooks/colab_reproduction.ipynb. To run the whole "
            "pipeline on the handcrafted baseline instead, set model.backbone: handcrafted in params.yaml."
        )
    return b


if __name__ == "__main__":
    main()
