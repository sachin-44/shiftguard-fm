"""Integration test of the MLflow Model Registry path: register, gated promotion with the
`previous` alias, rollback, and loading the champion back through the pyfunc flavour."""

import numpy as np
from conftest import synth
from mlflow import MlflowClient

from shiftguard.model import calibrated_deployable

MCFG = {"pca_components": 8, "C": 1.0, "review_rate": 0.1}


def test_promote_previous_alias_and_rollback(tmp_path, monkeypatch):
    import mlflow

    from shiftguard import registry

    monkeypatch.chdir(tmp_path)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlruns.db'}")
    mlflow.set_experiment("registry-test")
    client = MlflowClient()
    X, y = synth(400, 20, seed=1)
    Xv, yv = synth(300, 20, seed=2)
    v1 = calibrated_deployable(X, y, Xv, yv, "synthetic", MCFG, 0, "v1")
    v2 = calibrated_deployable(X[:300], y[:300], Xv, yv, "synthetic", MCFG, 1, "v2")
    name, versions, log = "sg-test", {}, []

    first = registry.register(v1, name, {"stage": "initial"}, client)
    versions["v1"] = first
    client.set_registered_model_alias(name, "champion", first)
    on_event = registry.registry_events(client, name, versions, log)

    on_event("promote", 10, v2, {"deployed": "v2", "gate": {"passed": True}})
    assert client.get_model_version_by_alias(name, "champion").version == versions["v2"]
    assert client.get_model_version_by_alias(name, "previous").version == first

    on_event("block", 12, v2, {"gate": {"passed": False}})
    assert client.get_model_version_by_alias(name, "champion").version == versions["v2"]

    on_event("rollback", 14, v2, {"from": "v2", "to": "v1"})
    assert client.get_model_version_by_alias(name, "champion").version == first
    assert [e["event"] for e in log] == ["promote", "block", "rollback"]

    served = mlflow.pyfunc.load_model(f"models:/{name}@champion").unwrap_python_model().model
    assert served.version == "v1" and served.calibrated
    assert np.allclose(served.proba(Xv[:20]), v1.proba(Xv[:20]))
