"""FastAPI inference service for the AI4I predictive-maintenance model.

The model is loaded from the MLflow Model Registry: whichever version of MODEL_NAME holds the
MODEL_ALIAS alias (default "champion"). The alert threshold and semantic version are read from
that version's tags, so promoting a new version in the registry changes what this API serves.
"""
import os
from pathlib import Path
from typing import Literal

import mlflow
import pandas as pd
from fastapi import FastAPI
from mlflow import MlflowClient
from pydantic import BaseModel, ConfigDict, Field

MODEL_NAME = os.environ.get("MODEL_NAME", "ai4i-failure-classifier")
MODEL_ALIAS = os.environ.get("MODEL_ALIAS", "champion")
mlflow.set_tracking_uri(os.environ.get(
    "MLFLOW_TRACKING_URI", f"sqlite:///{Path(__file__).with_name('mlflow.db').as_posix()}"))

served = MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{served.version}")
threshold = float(served.tags["threshold"])
semver = served.tags["semver"]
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
    return {"model_name": MODEL_NAME, "model_version": served.version, "semver": semver,
            "run_id": served.run_id, "threshold": threshold}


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
