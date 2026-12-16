"""Stage `registry`: MLflow Model Registry with a `champion` alias, gated promotion and rollback.

1. Registers the initial champion as version 1, alias `champion`. It is built by
   simulate.build_world with the same calibrated recipe as E4 (Platt scaling on the clean
   validation images), so the registered, replayed and served models are all calibrated.
2. Replays the `failed_update` scenario with the ShiftGuard controller on the demo seed chosen by
   the rule declared in docs/AMENDMENT_1.md (section 7): the first confirmatory seed, in order, on
   which ShiftGuard both promotes and rolls back (else the first with a promotion). Every
   promotion registers a new version and moves `champion`; a blocked candidate is logged
   but never registered; a rollback moves `champion` back to the previous version.
3. Writes results/registry_log.json. The model that ships to models/champion.joblib (served by
   the API when no MLflow server is configured) is decided by `release`: the final champion if it
   passes the release gate, else the previous release (results/release.json, docs/RELEASE.md).
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import joblib
import mlflow
import mlflow.pyfunc
import numpy as np
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from .config import load_params, path
from .simulate import _json, available_backbone, build_world, frozen_params, make_stream, run_policy


class ShiftGuardPyfunc(mlflow.pyfunc.PythonModel):
    """MLflow wrapper: input = feature rows, output = defect probability + decision."""

    def load_context(self, context):
        self.model = joblib.load(context.artifacts["deployed_model"])

    def predict(self, context, model_input, params=None):
        import numpy as np
        import pandas as pd

        X = np.asarray(model_input, dtype=np.float32)
        p = self.model.proba(X)
        return pd.DataFrame({"p_defect": p, "decision": self.model.decide(p)})


def register(model, name: str, tags: dict, client: MlflowClient) -> str:
    with tempfile.TemporaryDirectory() as d, mlflow.start_run(run_name=f"register-{model.version}") as run:
        f = Path(d) / "deployed_model.joblib"
        joblib.dump(model, f)
        mlflow.log_params({"backbone": model.backbone, "threshold": model.threshold, "margin": model.margin})
        mlflow.log_metrics(
            {f"val_{k}": float(v) for k, v in model.baseline.items() if isinstance(v, (int, float, np.number))}
        )
        mlflow.pyfunc.log_model(
            name="model",
            python_model=ShiftGuardPyfunc(),
            artifacts={"deployed_model": str(f)},
            code_paths=[str(Path(__file__).parent)],
        )
        mv = mlflow.register_model(f"runs:/{run.info.run_id}/model", name)
    for k, v in tags.items():
        client.set_model_version_tag(name, mv.version, k, str(v))
    return mv.version


def registry_events(client: MlflowClient, name: str, versions: dict, log: list):
    """Callback for simulate.run_policy that mirrors controller events into the registry:
    promote = register a new version, move `previous` to the old champion and `champion` to the
    new one; block = log only (nothing registered); rollback = move `champion` back."""

    def on_event(kind, t, model, info):
        if kind == "promote":
            v = register(model, name, {"gate": "passed", "batch": t}, client)
            versions[model.version] = v
            prev = client.get_model_version_by_alias(name, "champion").version
            client.set_registered_model_alias(name, "previous", prev)
            client.set_registered_model_alias(name, "champion", v)
            log.append(
                {
                    "t": t,
                    "event": "promote",
                    "model": model.version,
                    "registry_version": v,
                    "deployed_artifact": info["deployed"],
                    "gate": info["gate"],
                }
            )
        elif kind == "block":
            log.append({"t": t, "event": "block", "model": model.version, "gate": info["gate"]})
        elif kind == "rollback":
            target = versions[info["to"]]
            client.set_registered_model_alias(name, "champion", target)
            log.append(
                {"t": t, "event": "rollback", "from": info["from"], "to": info["to"], "registry_version": target}
            )

    return on_event


def export_snapshot(client, name: str, out) -> dict:
    """Write the Model Registry state (every version, its tags, run metrics and the aliases) to
    JSON, so the registry can be inspected without the MLflow database."""
    model = client.get_registered_model(name)
    versions = []
    for mv in sorted(client.search_model_versions(f"name='{name}'"), key=lambda m: int(m.version)):
        run = client.get_run(mv.run_id) if mv.run_id else None
        versions.append(
            {
                "version": mv.version,
                "aliases": list(mv.aliases),
                "tags": dict(mv.tags),
                "run_id": mv.run_id,
                "metrics": dict(run.data.metrics) if run else {},
                "params": dict(run.data.params) if run else {},
            }
        )
    snap = {"model_name": name, "aliases": dict(model.aliases), "versions": versions}
    out.write_text(json.dumps(snap, indent=2, default=_json))
    return snap


def demo_seed(p: dict) -> tuple[int, str]:
    """Amendment 1, section 7: the first confirmatory seed on which shiftguard in failed_update
    both promotes and rolls back; else the first with a promotion; else the first seed."""
    import pandas as pd

    f = path("results", "stream", "stream_runs.csv")
    if f.exists():
        r = pd.read_csv(f)
        r = r[(r.scenario == "failed_update") & (r.policy == "shiftguard") & r.seed.isin(p["seeds"])]
        r = r.set_index("seed").reindex([s for s in p["seeds"] if s in set(r.seed)])
        both = r[(r.promotions > 0) & (r.rollbacks > 0)]
        if len(both):
            return int(both.index[0]), "first seed with a promotion and a rollback"
        some = r[r.promotions > 0]
        if len(some):
            return int(some.index[0]), "no seed had both; first seed with a promotion"
    return int(p["seeds"][0]), "no promotion on any seed; first seed"


def _golden(world):
    va = world.idx["val_gate"]
    return va, world.F["clean"][va].astype(np.float32), world.y[va]


def release(p: dict, backbone: str, world, seed: int, final_model) -> dict:
    """Decide which model ships and export it with the CI release fixtures.

    The registry champion ships only if it passes the release gate (params release_gate) on the
    golden-gate half of validation of its own seed. If it fails, the gate does what a release gate
    is for: the last released model stays in service. That is the initial champion of the
    previous release seed (params release.previous_release_seed), rebuilt with today's code so its
    golden set is also the Amendment 1 golden-gate half. This rule was added on 16 Dec 2026,
    after the seed-400 registry champion failed the gate; see docs/RELEASE.md. Both gate results
    are written to results/release.json, pass or fail.
    """
    from PIL import Image

    from .release_gate import check

    rules = p["release_gate"]
    _, Xd, yd = _golden(world)
    demo_gate = check(final_model, Xd, yd, rules)
    out = {
        "rule": "ship the registry champion if it passes the release gate, else keep the previous release",
        "rule_added": "2026-12-16, after the seed-400 registry champion failed the gate (post hoc)",
        "registry_seed": seed,
        "registry_champion": final_model.version,
        "registry_champion_gate": demo_gate,
    }
    if demo_gate["passed"]:
        ship_world, ship_model, ship_seed = world, final_model, seed
        out["decision"] = "registry champion ships"
    else:
        ship_seed = int(p["release"]["previous_release_seed"])
        ship_world = build_world(p, backbone, ship_seed)
        ship_model = ship_world.champion
        out["decision"] = "registry champion blocked by the release gate; previous release kept"
    va, Xs, ys = _golden(ship_world)
    out["shipped_seed"] = ship_seed
    out["shipped_model"] = ship_model.version
    out["shipped_gate"] = check(ship_model, Xs, ys, rules)

    joblib.dump(ship_model, path("models", "champion.joblib"))
    joblib.dump(ship_world.monitor, path("models", "drift_monitor.joblib"))
    # Release fixture for the CI gate: the GOLDEN-GATE half of validation of the shipped model's
    # seed (the set the promotion gate uses). No model was fit, calibrated or thresholded on these
    # images, and the test split is never exported, so CI never looks at test data.
    np.savez_compressed(
        path("tests", "fixtures", "golden.npz"), X=Xs, y=ys, backbone=backbone, seed=ship_seed, split="val_gate"
    )
    # One real golden image (already 224x224, lossless PNG) and its published feature row, so the
    # Docker smoke test can check that /predict on the image matches /predict/features on the row.
    images = np.load(path(p["data"]["processed_dir"], "images.npy"), mmap_mode="r")
    k = int(va[np.flatnonzero(ship_world.y[va] == 1)[0]])
    Image.fromarray(np.asarray(images[k])).save(path("tests", "fixtures", "golden_image.png"))
    np.save(path("tests", "fixtures", "golden_image_features.npy"), ship_world.F["clean"][k].astype(np.float32))
    return out


def main() -> None:
    p = frozen_params(load_params())
    name = p["mlflow"]["model_name"]
    mlflow.set_tracking_uri(p["mlflow"]["tracking_uri"])
    mlflow.set_experiment("registry")
    client = MlflowClient()
    backbone = available_backbone(p)
    seed, why = demo_seed(p)
    world = build_world(p, backbone, seed)
    log: list[dict] = []
    versions: dict[str, str] = {}

    # Start from an empty registered model so a rerun does not stack versions from older runs.
    try:
        client.delete_registered_model(name)
    except MlflowException:
        pass
    v1 = register(world.champion, name, {"stage": "initial", "gate": "offline"}, client)
    versions[world.champion.version] = v1
    client.set_registered_model_alias(name, "champion", v1)
    log.append(
        {"t": None, "event": "register", "model": world.champion.version, "registry_version": v1, "alias": "champion"}
    )

    on_event = registry_events(client, name, versions, log)

    stream = make_stream(world, "failed_update", seed)
    summary, trace = run_policy(world, stream, "failed_update", "shiftguard", seed, on_event=on_event)
    final = client.get_model_version_by_alias(name, "champion")
    out = {
        "model_name": name,
        "backbone": backbone,
        "seed": seed,
        "seed_rule": why,
        "final_champion_version": final.version,
        "events": log,
        "summary": summary,
    }
    path("results", "registry_log.json").write_text(json.dumps(out, indent=2, default=_json))
    final_model = mlflow.pyfunc.load_model(f"models:/{name}@champion").unwrap_python_model().model
    rel = release(p, backbone, world, seed, final_model)
    path("results", "release.json").write_text(json.dumps(rel, indent=2, default=_json))
    export_snapshot(client, name, path("results", "registry_snapshot.json"))
    print(json.dumps({k: v for k, v in out.items() if k != "events"}, default=_json)[:400])
    for e in log:
        print(e["event"], e.get("t"), e.get("model", e.get("to")), e.get("registry_version"))


if __name__ == "__main__":
    main()
