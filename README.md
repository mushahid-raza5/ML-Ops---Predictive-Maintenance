# AI4I 2020 Predictive Maintenance: AutoML, Deployment, Monitoring

End-to-end MLOps project: train with AutoML, deploy behind an API, monitor data drift, and test a sensor-unit fault.

## Task
Dataset: UCI AI4I 2020 (10,000 machine runs, 3.39% failures). Predict `machine_failure` from product type, air/process temperature, rotational speed, torque, tool wear.

## Pipeline
| Step | Tool |
|---|---|
| Split 60/20/20 stratified (seed 42) | scikit-learn |
| Metric: average precision (PR-AUC); alert threshold = best recall at precision >= 0.80 on validation | scikit-learn |
| AutoML over LightGBM / XGBoost / Random Forest | FLAML |
| Experiment tracking + Model Registry (semantic versions, `@champion` alias) | MLflow (SQLite backend) |
| Deployment (`/health`, `/predict`), loads `models:/ai4i-failure-classifier@champion` | FastAPI + uvicorn |
| Monitoring (data drift on inputs and scores) + drift alert | Evidently |

## Run
Open `ai4i_final_project.ipynb` in Colab (CPU), or locally with Python 3.13:
```bash
pip install -r requirements.txt
python src/pipeline.py      # trains, serves, evaluates clean + changed test (~3 min on CPU)
python src/eda.py           # EDA figures in assets/
mlflow ui --backend-store-uri sqlite:///ai4i_artifacts/mlflow.db   # runs + registry at http://127.0.0.1:5000
```
Pre-generated reports and metrics from our run are in `reports/`. Outputs land in `ai4i_artifacts/` (`mlflow.db` tracking + registry database, `mlartifacts/` model files, `clean_monitoring.html`, `changed_monitoring.html`, `demo_metrics.csv`).
The API server started by the pipeline shuts down automatically when the script (or notebook kernel) exits.

## Model Registry
Each pipeline run registers the winning model as a new version of `ai4i-failure-classifier`, with its input schema and these tags: `semver`, `threshold`, `algorithm`, `features`, `config` and `validation_ap`.

| Change vs. the previous registered version | Version bump | Example |
|---|---|---|
| Input features changed (breaks API callers) | MAJOR | 1.4.2 → 2.0.0 |
| Different algorithm or hyperparameters | MINOR | 1.4.2 → 1.5.0 |
| Same algorithm and hyperparameters, retrained | PATCH | 1.4.2 → 1.4.3 |

**Promotion gate:** the new version gets the `@champion` alias only if its validation AP is at least the current champion's. The API serves whichever version holds `@champion` and reports it in `/health` and every `/predict` response (`model_version`, `semver`, `run_id`, `threshold`).

## Drift alert
Each batch sent to the API gets an Evidently report with one drift test per column (8 columns: 6 inputs, the failure score and the prediction).
**Alert rule: raise an alert if any column drifts.** The pipeline prints `ALERT [<batch>]: drift detected in ... column(s)`, and logs `<batch>_drift_alert` (0/1), `<batch>_drifted_columns` (count) and a tag listing the drifted columns to the MLflow run.
We don't rely on Evidently's dataset-level verdict, because it needs at least 50% of columns to drift and would miss a fault in a single sensor.

## Results (held-out test, 2,000 rows)
| | AP | Precision | Recall | Predicted failure rate | Drifted columns | Alert |
|---|---|---|---|---|---|---|
| Clean test | 0.783 | 0.884 | 0.559 | 2.15% | 0 of 8 | no |
| Changed test (air + process temperature shifted by -273.15) | 0.527 | 0.917 | 0.324 | 1.20% | 2 of 8 | **yes** |

AutoML winner: LightGBM (validation AP 0.760 vs XGBoost 0.721, Random Forest 0.700).
Evidently flags drift in exactly the two changed columns (`air_temp_k`, `process_temp_k`), so the alert fires. Evidently's overall dataset-drift verdict stays "not detected" because 25% is below its 50% rule, which is why the alert uses per-column tests.

Optional experiment (validation only): adding `temperature_gap = process - air` and `power = torque * angular speed` lifts validation AP to 0.819, and dropping absolute temperatures makes the model immune to the unit error.

## Team contributions
| Member | Part |
|---|---|
| _Name 1_ | Dataset, EDA, train/val/test split |
| _Name 2_ | Metric, FLAML AutoML, MLflow tracking |
| _Name 3_ | FastAPI deployment, test inference |
| _Name 4_ | Evidently monitoring, changed-data experiment, slides, video demo |

(Edit names to match your group.)
