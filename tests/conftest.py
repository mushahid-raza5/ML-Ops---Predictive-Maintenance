"""Shared fixtures. Tests run offline on synthetic AI4I-shaped data (tests/synthetic.py), so CI
needs no download."""
import sys
from pathlib import Path

import mlflow
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import data  # noqa: E402  (needs src/ on the path)
import registry  # noqa: E402
from config import TARGET  # noqa: E402

from synthetic import FAILURE_FLAGS, make_raw  # noqa: E402,F401  (re-exported for the tests)


@pytest.fixture(scope="session")
def _raw():
    return make_raw()


@pytest.fixture
def raw(_raw):
    """Fresh copy per test, so a test can corrupt it freely."""
    return _raw.copy()


@pytest.fixture(scope="session")
def splits(_raw):
    """(train, validation, test) from the synthetic data."""
    return data.split(data.prepare(_raw))


def _tracking(root, monkeypatch):
    """Point registry.setup_tracking at a throwaway SQLite store under `root`."""
    monkeypatch.setattr(registry, "ARTIFACTS", root)
    monkeypatch.setattr(registry, "TRACKING_URI", f"sqlite:///{(root / 'mlflow.db').as_posix()}")
    monkeypatch.chdir(root)   # MLflow's SQLite store creates ./mlruns; keep it out of the repo
    return registry.setup_tracking()


@pytest.fixture
def mlflow_client(tmp_path, monkeypatch):
    """MlflowClient on an empty, per-test tracking store and model registry."""
    client = _tracking(tmp_path, monkeypatch)
    yield client
    while mlflow.active_run():
        mlflow.end_run()


@pytest.fixture(scope="module")
def module_mlflow(tmp_path_factory):
    """Same as mlflow_client, but shared by every test in a module (the store is slow to create)."""
    with pytest.MonkeyPatch.context() as mp:
        yield _tracking(tmp_path_factory.mktemp("mlflow"), mp)


def make_selection(splits, ap=0.70, C=1.0, threshold=0.5):
    """A select_model-style result for a logistic regression, attached to a fresh MLflow run.

    `ap` is the claimed validation AP (drives the promotion gate); `C` changes the config (the semver).
    """
    from sklearn.linear_model import LogisticRegression

    train = splits[0]
    model = LogisticRegression(C=C, max_iter=1000).fit(data.encode_features(train), train[TARGET])
    with mlflow.start_run(run_name="test selection") as run:
        pass
    return {"run_id": run.info.run_id, "winner": "logistic_regression", "model": model, "config": {"C": C},
            "threshold": threshold, "validation_ap": ap, "validation_recall": 0.5}
