"""Backward-compatible entry point: `python src/pipeline.py` runs the Prefect flow in src/flow.py.

The pipeline code lives in modules, one per MLOps stage:
  config.py      settings, schema, paths, MLflow names
  data.py        ingest, schema validation, split
  training.py    baselines + FLAML AutoML, threshold, baseline gate
  registry.py    MLflow tracking, Model Registry, semantic versioning, promotion gate
  deployment.py  start/stop the FastAPI service (serve.py)
  monitoring.py  production validation, Evidently drift report, drift alert, simulated faults
  flow.py        the Prefect flow wiring the stages together
"""
from flow import training_pipeline

if __name__ == "__main__":
    training_pipeline()
