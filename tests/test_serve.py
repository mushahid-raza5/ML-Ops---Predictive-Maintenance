"""The FastAPI service (src/serve.py), called in-process through FastAPI's TestClient.

serve.py loads the @champion model when it is imported, so the fixture first registers a model
in a throwaway registry, then imports serve pointing at it. Every test runs twice: loading from the
registry (the pipeline) and from an exported bundle (the Docker image). No server or Docker needed.
"""
import importlib
import sys

import mlflow
import pytest
from fastapi.testclient import TestClient

import data
import export_model
import registry
from config import FEATURES
from conftest import make_selection


@pytest.fixture(scope="module")
def champion(module_mlflow, splits):
    return registry.register_and_promote(module_mlflow, make_selection(splits, threshold=0.3),
                                         data.encode_features(splits[0]))


@pytest.fixture(scope="module", params=["registry", "bundle"])
def api(request, module_mlflow, champion, tmp_path_factory):
    served = champion
    with pytest.MonkeyPatch.context() as mp:
        if request.param == "registry":
            mp.setenv("MLFLOW_TRACKING_URI", mlflow.get_tracking_uri())
            mp.delenv("MODEL_DIR", raising=False)
        else:
            bundle = tmp_path_factory.mktemp("bundle") / "model"
            export_model.export_champion(module_mlflow, bundle)
            mp.setenv("MODEL_DIR", str(bundle))
        sys.modules.pop("serve", None)
        serve = importlib.import_module("serve")
        yield TestClient(serve.app), served, serve
    sys.modules.pop("serve", None)


def _rows(splits, n=5):
    return splits[2][FEATURES].head(n).to_dict("records")


def test_health_reports_champion(api):
    client, served, _ = api
    body = client.get("/health").json()
    assert body["status"] == "ready"
    assert (body["model_version"], body["semver"], body["threshold"]) == (served.version, "1.0.0", 0.3)


def test_predict_matches_model_and_threshold(api, splits):
    client, served, serve = api
    body = client.post("/predict", json={"rows": _rows(splits)}).json()
    expected = serve.model.predict_proba(data.encode_features(splits[2].head(5)))[:, 1]
    assert body["model_version"] == served.version
    assert body["scores"] == pytest.approx(expected.tolist())
    assert body["predictions"] == [int(s >= 0.3) for s in expected]


@pytest.mark.parametrize("change", [
    lambda row: row.update(product_type="X"),        # unknown product type
    lambda row: row.update(torque_nm="high"),        # wrong type
    lambda row: row.update(power_w=1.0),             # unexpected field
    lambda row: row.pop("tool_wear_min"),            # missing field
])
def test_predict_rejects_invalid_rows(api, splits, change):
    client, _, _ = api
    rows = _rows(splits, 1)
    change(rows[0])
    assert client.post("/predict", json={"rows": rows}).status_code == 422


def test_predict_rejects_empty_batch(api):
    client, _, _ = api
    assert client.post("/predict", json={"rows": []}).status_code == 422
