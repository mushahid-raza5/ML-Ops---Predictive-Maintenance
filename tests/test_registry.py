"""Model Registry: semantic versioning and the promotion gate (src/registry.py)."""
from types import SimpleNamespace

import pytest

import data
import registry
from config import FEATURES, MODEL_NAME, SERVING_ALIAS
from conftest import make_selection

FEATURE_TAG = ",".join(FEATURES)


def _version(semver, features=FEATURE_TAG, config='{"C": 1}'):
    return SimpleNamespace(tags={"semver": semver, "features": features, "config": config})


@pytest.mark.parametrize("previous, features, config, expected", [
    (None, FEATURE_TAG, '{"C": 1}', "1.0.0"),                          # first model
    (_version("1.2.3"), FEATURE_TAG, '{"C": 1}', "1.2.4"),             # same setup, retrained: PATCH
    (_version("1.2.3"), FEATURE_TAG, '{"C": 2}', "1.3.0"),             # new hyperparameters: MINOR
    (_version("1.2.3"), FEATURE_TAG + ",power_w", '{"C": 2}', "2.0.0"),  # new inputs: MAJOR
])
def test_next_semver(previous, features, config, expected):
    assert registry.next_semver(previous, features, config) == expected


def test_register_and_promote_versions_and_gates(mlflow_client, splits):
    X_example = data.encode_features(splits[0])
    assert registry.current_champion(mlflow_client) is None

    first = registry.register_and_promote(mlflow_client, make_selection(splits, ap=0.70), X_example)
    assert (int(first.version), first.tags["semver"]) == (1, "1.0.0")
    assert first.tags["threshold"] == "0.5" and first.tags["features"] == FEATURE_TAG

    # Same config, worse validation AP: registered as a patch, but the champion stays v1.
    worse = registry.register_and_promote(mlflow_client, make_selection(splits, ap=0.60), X_example)
    assert int(worse.version) == 1
    assert registry.latest_version(mlflow_client).tags["semver"] == "1.0.1"

    # New config, better AP: minor bump (numbering continues after the rejected 1.0.1) and promoted.
    better = registry.register_and_promote(mlflow_client, make_selection(splits, ap=0.80, C=0.1), X_example)
    assert (int(better.version), better.tags["semver"]) == (3, "1.1.0")
    assert int(mlflow_client.get_model_version_by_alias(MODEL_NAME, SERVING_ALIAS).version) == 3
