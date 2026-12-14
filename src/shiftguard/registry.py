"""Stage `registry`: MLflow Model Registry with a `champion` alias, gated promotion and rollback.

1. Registers the initial champion as version 1, alias `champion`. It is built by
   simulate.build_world with the same calibrated recipe as E4 (Platt scaling on the clean
   validation images), so the registered, replayed and served models are all calibrated.
2. Replays the `failed_update` scenario (first evaluation seed) with the ShiftGuard controller. Every
   promotion registers a new version and moves `champion`; a blocked candidate is logged
   but never registered; a rollback moves `champion` back to the previous version.
3. Writes results/registry_log.json and exports the final champion to
   models/champion.joblib, which the API serves when no MLflow server is configured.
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
        mlflow.log_metrics({f"val_{k}": float(v) for k, v in model.baseline.items()})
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


def main() -> None:
    p = frozen_params(load_params())
    name = p["mlflow"]["model_name"]
    mlflow.set_tracking_uri(p["mlflow"]["tracking_uri"])
    mlflow.set_experiment("registry")
    client = MlflowClient()
    backbone = available_backbone(p)
    seed = p["seeds"][0]
    world = build_world(p, backbone, seed)
    log: list[dict] = []
    versions: dict[str, str] = {}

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
        "final_champion_version": final.version,
        "events": log,
        "summary": summary,
    }
    path("results", "registry_log.json").write_text(json.dumps(out, indent=2, default=_json))
    final_model = mlflow.pyfunc.load_model(f"models:/{name}@champion").unwrap_python_model().model
    joblib.dump(final_model, path("models", "champion.joblib"))
    joblib.dump(world.monitor, path("models", "drift_monitor.joblib"))
    te = world.idx["test"]
    np.savez_compressed(
        path("tests", "fixtures", "golden.npz"),
        X=world.F["clean"][te].astype(np.float32),
        y=world.y[te],
        backbone=backbone,
    )
    print(json.dumps({k: v for k, v in out.items() if k != "events"}, default=_json)[:400])
    for e in log:
        print(e["event"], e.get("t"), e.get("model", e.get("to")), e.get("registry_version"))


if __name__ == "__main__":
    main()
