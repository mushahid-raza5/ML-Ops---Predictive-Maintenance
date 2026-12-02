"""FastAPI inference service for the AI4I predictive-maintenance model."""
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

bundle = joblib.load(Path(__file__).with_name("model.joblib"))
model = bundle["model"]
threshold = bundle["threshold"]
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


@app.get("/health")
def health():
    return {"status": "ready", "run_id": bundle["run_id"], "threshold": threshold}


@app.post("/predict")
def predict(batch: Batch):
    features = pd.DataFrame([r.model_dump() for r in batch.rows])
    features["product_type"] = features["product_type"].map({"L": 0, "M": 1, "H": 2})
    scores = model.predict_proba(features)[:, 1]
    return {"run_id": bundle["run_id"], "threshold": threshold,
            "scores": scores.tolist(), "predictions": (scores >= threshold).astype(int).tolist()}
