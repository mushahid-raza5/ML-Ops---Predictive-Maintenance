"""MLflow tracking setup and Model Registry: register, version (semver) and promote models."""
import json

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature

from config import ARTIFACTS, EXPERIMENT, FEATURES, MODEL_NAME, SERVING_ALIAS, TRACKING_URI


def setup_tracking():
    """Point MLflow at the SQLite store and the project experiment; artifacts stay inside ai4i_artifacts/."""
    ARTIFACTS.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(ARTIFACTS / "mlartifacts").as_uri())
    mlflow.set_experiment(EXPERIMENT)
    return MlflowClient()


def current_champion(client):
    """Registry version that currently holds the serving alias, or None on the first run."""
    try:
        return client.get_model_version_by_alias(MODEL_NAME, SERVING_ALIAS)
    except MlflowException:
        return None


def latest_version(client):
    """Most recently registered version (promoted or not), or None on the first run."""
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    return max(versions, key=lambda v: int(v.version), default=None)


def next_semver(previous, features, config):
    """Semantic version for a new model, compared with the previous registered version.

    MAJOR: input features changed (breaking change for API callers).
    MINOR: different algorithm or hyperparameters.
    PATCH: same algorithm and hyperparameters, retrained.
    Numbering continues from the latest version, so a version rejected by the gate never gets reused.
    """
    if previous is None:
        return "1.0.0"
    major, minor, patch = map(int, previous.tags["semver"].split("."))
    if previous.tags["features"] != features:
        return f"{major + 1}.0.0"
    if previous.tags["config"] != config:
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def register_and_promote(client, selection, X_example):
    """Log the selected model as a new registry version, tag it, and promote it if it passes the gate.

    `selection` is the dict returned by training.select_model. Returns the version now serving.
    """
    feature_tag = ",".join(FEATURES)
    config_tag = json.dumps({"algorithm": selection["winner"], **selection["config"]}, sort_keys=True)
    semver = next_semver(latest_version(client), feature_tag, config_tag)
    champion = current_champion(client)
    model, val_ap = selection["model"], selection["validation_ap"]

    with mlflow.start_run(run_id=selection["run_id"]):
        info = mlflow.sklearn.log_model(model, artifact_path="model", registered_model_name=MODEL_NAME,
                                        signature=infer_signature(X_example, model.predict(X_example)),
                                        input_example=X_example.head(3))
        mlflow.set_tag("model_semver", semver)
    version = info.registered_model_version
    tags = {"semver": semver, "threshold": selection["threshold"], "algorithm": selection["winner"],
            "features": feature_tag, "config": config_tag, "validation_ap": val_ap,
            "validation_recall": selection["validation_recall"]}
    for key, value in tags.items():
        client.set_model_version_tag(MODEL_NAME, version, key, str(value))
    client.update_model_version(MODEL_NAME, version,
                                description=f"v{semver}: {selection['winner']}, validation AP {val_ap:.3f}")

    # Promotion gate: the new version becomes the champion only if it is at least as good on validation.
    if champion is None or val_ap >= float(champion.tags["validation_ap"]):
        client.set_registered_model_alias(MODEL_NAME, SERVING_ALIAS, version)
        print(f"Registered {MODEL_NAME} v{version} (semver {semver}) and promoted it to @{SERVING_ALIAS}")
    else:
        print(f"Registered {MODEL_NAME} v{version} (semver {semver}); kept v{champion.version} as "
              f"@{SERVING_ALIAS} (validation AP {val_ap:.3f} < {float(champion.tags['validation_ap']):.3f})")
    return current_champion(client)
