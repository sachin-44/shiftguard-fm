"""One-command lifecycle demonstration with a tamper-evident audit log.

    python -m shiftguard.lifecycle                 # the shipped system (params serving: the update check);
                                                   # writes results/lifecycle_update_check/
    python -m shiftguard.lifecycle --gate tuned    # the original demo with the old tuned gate, pinned by name;
                                                   # writes results/lifecycle/
    python -m shiftguard.lifecycle verify [--gate ...]    # re-check the audit log's hash chain

It replays two camera streams (VisA, the production DINOv2 backbone, ShiftGuard as frozen; seed and
streams chosen by the rule in `pick_streams`: one stream where a candidate is promoted and later
rolled back, one where a candidate is blocked) through every lifecycle stage and records each step in an
append-only JSON-lines audit log in which every record carries the SHA-256 of the previous one:

  monitor   per batch: drift statistics (K-S, nearest-neighbour), live error estimate, review rate
  decide    per batch: the rule that fired and the action (continue, investigate, retrain, rollback)
  validate  each candidate's gate result (held-out checks, cost, artifact parity)
  deploy    each promotion: the new model version and the SHA-256 of its serialised artifact
  rollback  each rollback: from which version to which, and the artifact restored
  block     each rejected candidate and why

Deployed artifacts are written to results/lifecycle/artifacts/<version>.joblib and the live model is
the one named in results/lifecycle/champion.json, which a rollback rewrites. Nothing here needs a
server: the MLflow registry stage (`python -m shiftguard.registry`) mirrors the same events into the
MLflow Model Registry. Any edit to the audit log breaks the chain and `verify` reports where.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys

import joblib

from .config import load_params, path
from .simulate import _json, available_backbone, build_world, frozen_params, make_stream, run_policy

GENESIS = "0" * 64
GATES = ("tuned", "update_check")


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _model_bytes(model) -> bytes:
    buf = io.BytesIO()
    joblib.dump(model, buf)
    return buf.getvalue()


class AuditLog:
    def __init__(self, f):
        self.f, self.prev, self.n = f, GENESIS, 0
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("")

    def write(self, stage: str, t, **fields) -> None:
        rec = {"seq": self.n, "stage": stage, "batch": t, **fields, "prev_sha256": self.prev}
        line = json.dumps(rec, sort_keys=True, default=_json)
        self.prev = _sha(line.encode())
        self.n += 1
        with self.f.open("a") as fh:
            fh.write(line + "\n")


def _outdir(gate: str = "tuned"):
    return path("results", "lifecycle" if gate == "tuned" else f"lifecycle_{gate}", "x").parent


def verify(f=None, gate: str = "tuned") -> dict:
    """Recompute the chain; report the first broken record, if any."""
    f = f or _outdir(gate) / "audit_log.jsonl"
    prev = GENESIS
    for i, line in enumerate(f.read_text().splitlines()):
        rec = json.loads(line)
        if rec.get("prev_sha256") != prev or rec.get("seq") != i:
            return {"ok": False, "first_bad_record": i, "records": i}
        prev = _sha(line.encode())
    return {"ok": True, "records": i + 1, "head_sha256": prev}


def pick_streams(p: dict, backbone: str) -> tuple[int, str, str]:
    """Selection rule (fixed in code, no result looked at by hand): the first confirmatory seed, in
    order, with one scenario in which ShiftGuard promotes a candidate and later rolls it back, and
    one in which it blocks a candidate; the first such scenarios in SCENARIOS order. The registry
    stage's own rule (failed_update only) finds no promotion on any confirmatory seed."""
    from .simulate import SCENARIOS

    for seed in p["seeds"]:
        world = build_world(p, backbone, seed)
        roll = block = None
        for sc in SCENARIOS:
            s, _ = run_policy(world, make_stream(world, sc, seed), sc, "shiftguard", seed)
            if roll is None and s.get("promotions", 0) and s.get("rollbacks", 0):
                roll = sc
            if block is None and s.get("blocked", 0):
                block = sc
            if roll and block:
                return seed, roll, block
    raise RuntimeError("no confirmatory seed shows a rollback and a block")


def main(gate: str | None = None) -> dict:
    """gate: "update_check" (the shipped system's default, params serving.gate_mode) or "tuned" (the frozen
    gate every earlier run used; the original demo, results/lifecycle/). Both replay the same seed and
    streams, which the tuned gate's selection rule picks."""
    p = frozen_params(load_params())
    gate = gate or p.get("serving", {}).get("gate_mode", "tuned")
    if gate not in GATES:
        raise ValueError(f"gate must be one of {GATES}")
    backbone = available_backbone(p)
    seed, roll_sc, block_sc = pick_streams(p, backbone)
    if gate != "tuned":
        sv = p["serving"]
        p["controller"]["gate"].update(
            mode=gate,
            check_on=sv["check_on"],
            served_label_delay=sv["served_label_delay"],
            served_batches=sv["served_batches"],
        )
    world = build_world(p, backbone, seed)
    out = _outdir(gate)
    art = out / "artifacts"
    art.mkdir(parents=True, exist_ok=True)
    log = AuditLog(out / "audit_log.jsonl")
    shas: dict[str, str] = {}

    def deploy(model, why: str, t) -> str:
        b = _model_bytes(model)
        s = _sha(b)
        (art / f"{model.version}.joblib").write_bytes(b)
        shas[model.version] = s
        (out / "champion.json").write_text(
            json.dumps({"version": model.version, "artifact_sha256": s, "batch": t, "why": why})
        )
        return s

    s0 = deploy(world.champion, "initial release", None)
    log.write("deploy", None, version=world.champion.version, artifact_sha256=s0, why="initial release, offline gate")

    events: list[tuple] = []  # (batch, stage, fields), written after each batch's monitor/decide records
    current = {"stream": None}

    def on_event(kind, t, model, info):
        if kind == "promote":
            events.append((t, "validate", {"candidate": model.version, "gate": info["gate"], "passed": True}))
            s = deploy(model, "gate passed", t)
            events.append(
                (t, "deploy", {"version": model.version, "artifact_sha256": s, "deployed_artifact": info["deployed"]})
            )
        elif kind == "block":
            why = "artifact parity failed" if info.get("artifact") else "gate failed"
            events.append((t, "validate", {"candidate": model.version, "gate": info["gate"], "passed": False}))
            events.append((t, "block", {"candidate": model.version, "reason": why}))
        elif kind == "rollback":
            target = info["to"]
            restored = (art / f"{target}.joblib").read_bytes()
            if _sha(restored) != shas[target]:
                raise RuntimeError("restored artifact does not match the one deployed")
            champ = {"version": target, "artifact_sha256": shas[target], "batch": t, "why": "rollback"}
            (out / "champion.json").write_text(json.dumps(champ))
            events.append(
                (t, "rollback", {"from_version": info["from"], "to_version": target, "artifact_sha256": shas[target]})
            )

    keys = ("ks_drift", "nn_drift", "nn_p", "batch_review_rate", "oracle_ba", "defect_rate")
    summaries = {}
    for sc in (roll_sc, block_sc):
        events.clear()
        current["stream"] = sc
        log.write("stream_start", None, stream=sc, champion=json.loads((out / "champion.json").read_text())["version"])
        summary, trace = run_policy(world, make_stream(world, sc, seed), sc, "shiftguard", seed, on_event=on_event)
        summaries[sc] = {
            k: int(summary.get(k, 0)) for k in ("retrains", "promotions", "blocked", "rollbacks", "harmful_updates")
        }
        for r in trace:
            log.write("monitor", r["t"], stream=sc, **{k: r.get(k) for k in keys if k in r}, model=r["model"])
            log.write("decide", r["t"], stream=sc, rule=r["rule"], action=r["action"])
            for t, stage, fields in events:
                if t == r["t"]:
                    log.write(stage, t, stream=sc, **fields)
        # every stream starts from the released model, as in the experiments
        s0 = deploy(world.champion, "stream end: back to the release", None)
        log.write(
            "deploy",
            None,
            stream=sc,
            version=world.champion.version,
            artifact_sha256=s0,
            why="reset to the release for the next stream",
        )
    res = {
        "backbone": backbone,
        "seed": seed,
        "streams": summaries,
        "selection_rule": "first confirmatory seed with a promote-then-rollback stream and a blocked-candidate stream",
        "final_champion": json.loads((out / "champion.json").read_text()),
        **({"gate": gate} if gate != "tuned" else {}),
        "audit": verify(out / "audit_log.jsonl"),
        "stages_recorded": sorted({json.loads(x)["stage"] for x in (out / "audit_log.jsonl").read_text().splitlines()}),
    }
    (out / "summary.json").write_text(json.dumps(res, indent=2, default=_json))
    print(json.dumps(res, indent=1, default=_json))
    return res


if __name__ == "__main__":
    args = sys.argv[1:]
    g = args[args.index("--gate") + 1] if "--gate" in args else None
    if args[:1] == ["verify"]:
        r = verify(gate=g or load_params().get("serving", {}).get("gate_mode", "tuned"))
        print(json.dumps(r))
        sys.exit(0 if r["ok"] else 1)
    main(g)
