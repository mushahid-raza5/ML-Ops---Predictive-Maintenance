"""FastAPI inference service for the AI4I predictive-maintenance model.

Two ways to load the model:
- Registry (default, used by the pipeline): whichever version of MODEL_NAME holds the MODEL_ALIAS
  alias (default "champion"). The alert threshold and semantic version come from that version's tags,
  so promoting a new version in the registry changes what this API serves.
- Bundle (MODEL_DIR set, used by the Docker image): an MLflow model folder exported from the registry
  by src/export_model.py, with the same serving info in serving.json. No tracking database needed.
"""
import json
import os
from pathlib import Path
from typing import Literal

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

MODEL_NAME = os.environ.get("MODEL_NAME", "ai4i-failure-classifier")
MODEL_ALIAS = os.environ.get("MODEL_ALIAS", "champion")
MODEL_DIR = os.environ.get("MODEL_DIR")


def load_from_registry():
    from mlflow import MlflowClient
    mlflow.set_tracking_uri(os.environ.get(
        "MLFLOW_TRACKING_URI", f"sqlite:///{Path(__file__).with_name('mlflow.db').as_posix()}"))
    served = MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    info = {"model_name": MODEL_NAME, "model_version": served.version, "semver": served.tags["semver"],
            "run_id": served.run_id, "threshold": float(served.tags["threshold"])}
    return mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{served.version}"), info


def load_from_bundle(model_dir):
    info = json.loads((Path(model_dir) / "serving.json").read_text())
    return mlflow.sklearn.load_model(model_dir), {**info, "threshold": float(info["threshold"])}


model, info = load_from_bundle(MODEL_DIR) if MODEL_DIR else load_from_registry()
threshold = info["threshold"]
app = FastAPI(title="AI4I Predictive Maintenance")


class Reading(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    product_type: Literal["L", "M", "H"]
    air_temp_k: float
    process_temp_k: float
    speed_rpm: float
    torque_nm: float
    tool_wear_min: float


class Batch(BaseModel):
    rows: list[Reading] = Field(min_length=1, max_length=5000)


def model_info():
    return dict(info)


@app.get("/health")
def health():
    return {"status": "ready", **model_info()}


@app.post("/predict")
def predict(batch: Batch):
    features = pd.DataFrame([r.model_dump() for r in batch.rows])
    features["product_type"] = features["product_type"].map({"L": 0, "M": 1, "H": 2})
    scores = model.predict_proba(features)[:, 1]
    return {**model_info(), "scores": scores.tolist(),
            "predictions": (scores >= threshold).astype(int).tolist()}
