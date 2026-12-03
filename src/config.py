"""Shared settings for the AI4I pipeline: data schema, paths and MLflow names."""
from pathlib import Path

SEED = 42

# Data source and schema (UCI AI4I 2020, CC BY 4.0)
DATA_URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
RAW_FILE = "ai4i2020.csv"
TARGET = "machine_failure"
SENSOR_COLUMNS = {"Air temperature [K]": "air_temp_k", "Process temperature [K]": "process_temp_k",
                  "Rotational speed [rpm]": "speed_rpm", "Torque [Nm]": "torque_nm",
                  "Tool wear [min]": "tool_wear_min"}
FEATURES = ["product_type", *SENSOR_COLUMNS.values()]
PRODUCT_CODES = {"L": 0, "M": 1, "H": 2}

# Metric: alert threshold = best recall with precision >= this, chosen on validation
TARGET_PRECISION = 0.80

# Paths (relative to the repo, so the pipeline works from any working directory)
REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
ARTIFACTS = REPO / "ai4i_artifacts"

# MLflow: SQLite backend, because the file store has no Model Registry
TRACKING_URI = f"sqlite:///{(ARTIFACTS / 'mlflow.db').as_posix()}"
EXPERIMENT = "AI4I predictive maintenance"
MODEL_NAME = "ai4i-failure-classifier"   # registered model name
SERVING_ALIAS = "champion"               # the API always serves the version holding this alias
