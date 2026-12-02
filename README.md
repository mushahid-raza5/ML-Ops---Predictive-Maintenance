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
| Experiment tracking, model artifact | MLflow |
| Deployment (`/health`, `/predict`) | FastAPI + uvicorn |
| Monitoring (data drift on inputs and scores) | Evidently |

## Run
Open `ai4i_final_project.ipynb` in Colab (CPU), or locally:
```bash
pip install -r requirements.txt
python src/pipeline.py      # trains, serves, evaluates clean + changed test
python src/eda.py           # EDA figures in assets/
```
Pre-generated reports and metrics from our run are in `reports/`. Outputs land in `ai4i_artifacts/` (MLflow runs, `model.joblib`, `clean_monitoring.html`, `changed_monitoring.html`, `demo_metrics.csv`).

## Results (held-out test, 2,000 rows)
| | AP | Precision | Recall | Predicted failure rate |
|---|---|---|---|---|
| Clean test | 0.783 | 0.884 | 0.559 | 2.15% |
| Changed test (air + process temperature shifted by -273.15) | 0.527 | 0.917 | 0.324 | 1.20% |

AutoML winner: LightGBM (validation AP 0.760 vs XGBoost 0.723, Random Forest 0.700).
Evidently flags drift in exactly the two changed columns (2 of 8 columns). Overall dataset drift is not declared because the share (25%) is below the 0.5 rule, so per-column drift and the metric drop are the real signal.

Optional experiment (validation only): adding `temperature_gap = process - air` and `power = torque * angular speed` lifts validation AP to 0.819, and dropping absolute temperatures makes the model immune to the unit error.

## Team contributions
| Member | Part |
|---|---|
| _Name 1_ | Dataset, EDA, train/val/test split |
| _Name 2_ | Metric, FLAML AutoML, MLflow tracking |
| _Name 3_ | FastAPI deployment, test inference |
| _Name 4_ | Evidently monitoring, changed-data experiment, slides, video demo |

(Edit names to match your group.)
