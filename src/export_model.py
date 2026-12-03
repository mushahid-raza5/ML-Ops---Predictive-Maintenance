"""Export the @champion model from the MLflow registry into docker/model/, for the Docker image.

    python src/export_model.py        # after the pipeline has run at least once
    docker build -t ai4i-api .

The bundle is a standard MLflow model folder (model.pkl, MLmodel, requirements.txt with the exact
library versions used in training) plus serving.json: version, semver, run id and alert threshold.
The image copies it, so the container needs neither the tracking database nor the training code.
"""
import json
import shutil
from pathlib import Path

import mlflow

from config import MODEL_NAME, REPO, SERVING_ALIAS

BUNDLE_DIR = REPO / "docker" / "model"


def write_serving_info(bundle_dir, model_version, semver, run_id, threshold):
    info = {"model_name": MODEL_NAME, "model_version": model_version, "semver": semver,
            "run_id": run_id, "threshold": float(threshold)}
    (Path(bundle_dir) / "serving.json").write_text(json.dumps(info, indent=2))
    return info


def export_champion(client, bundle_dir=BUNDLE_DIR):
    """Copy the version holding the serving alias into `bundle_dir` (replacing it). Returns serving info."""
    served = client.get_model_version_by_alias(MODEL_NAME, SERVING_ALIAS)
    shutil.rmtree(bundle_dir, ignore_errors=True)
    Path(bundle_dir).mkdir(parents=True)
    mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{MODEL_NAME}/{served.version}",
                                        dst_path=str(bundle_dir))
    return write_serving_info(bundle_dir, served.version, served.tags["semver"], served.run_id,
                              served.tags["threshold"])


if __name__ == "__main__":
    import registry
    info = export_champion(registry.setup_tracking())
    print(f"Exported {MODEL_NAME} v{info['model_version']} (semver {info['semver']}, "
          f"threshold {info['threshold']:.3f}) to {BUNDLE_DIR.relative_to(REPO)}")
