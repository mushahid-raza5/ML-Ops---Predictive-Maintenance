"""Shared fixtures. Tests run offline on synthetic AI4I-shaped data, so CI needs no download.

The synthetic data follows two of the real AI4I failure rules (overstrain and heat dissipation),
so models have a real signal to learn and the drift scenarios behave like they do on the real data.
"""
import sys
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import data  # noqa: E402  (needs src/ on the path)
import registry  # noqa: E402
from config import TARGET  # noqa: E402

FAILURE_FLAGS = ["TWF", "HDF", "PWF", "OSF", "RNF"]


def make_raw(n=3000, seed=0):
    """A raw frame with the UCI column names, ~3-5% failures, all values inside data.VALID_RANGES."""
    rng = np.random.default_rng(seed)
    product = rng.choice(["L", "M", "H"], size=n, p=[0.6, 0.3, 0.1])
    air = rng.normal(300, 2, n)
    process = air + 10 + rng.normal(0, 1, n)
    speed = rng.normal(1540, 180, n).clip(1170, 2890)
    torque = rng.normal(40, 10, n).clip(3, 77)
    wear = rng.integers(0, 254, n).astype(float)
    overstrain = wear * torque > pd.Series(product).map({"L": 11_000, "M": 12_000, "H": 13_000}).to_numpy()
    heat = (process - air < 8.6) & (speed < 1380)
    raw = pd.DataFrame({
        "UDI": np.arange(1, n + 1), "Product ID": [f"{p}{i:05d}" for i, p in enumerate(product)],
        "Type": product, "Air temperature [K]": air, "Process temperature [K]": process,
        "Rotational speed [rpm]": speed, "Torque [Nm]": torque, "Tool wear [min]": wear,
        "Machine failure": (overstrain | heat).astype(int)})
    for flag in FAILURE_FLAGS:
        raw[flag] = 0
    raw["OSF"], raw["HDF"] = overstrain.astype(int), heat.astype(int)
    return raw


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
