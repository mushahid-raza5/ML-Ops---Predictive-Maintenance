# AI4I 2020 Predictive Maintenance: AutoML, Deployment, Monitoring

End-to-end MLOps project: train with AutoML, deploy behind an API, monitor data drift, and test a sensor-unit fault.

## Task
Dataset: UCI AI4I 2020 (10,000 machine runs, 3.39% failures). Predict `machine_failure` from product type, air/process temperature, rotational speed, torque, tool wear.

## Pipeline
| Step | Tool |
|---|---|
| Orchestration: one task per stage, retries on download, optional cron schedule | Prefect |
| Ingest (records the data's sha256) + schema validation (columns, types, sensor ranges) | pandas |
| Split 60/20/20 stratified (seed 42) | scikit-learn |
| Metric: average precision (PR-AUC); alert threshold = best recall at precision >= 0.80 on validation | scikit-learn |
| AutoML over LightGBM / XGBoost / Random Forest | FLAML |
| Experiment tracking + Model Registry (semantic versions, `@champion` alias) | MLflow (SQLite backend) |
| Deployment (`/health`, `/predict`), loads `models:/ai4i-failure-classifier@champion` | FastAPI + uvicorn, Docker image |
| Monitoring: drift alert (inputs + scores) and performance alert, 5 production scenarios | Evidently |

## Metric and baselines
Only 3.4% of runs fail, so accuracy is meaningless: always predicting "no failure" scores 96.6%.
- **Primary metric: average precision (PR-AUC).** It measures how well the model ranks the rare failures above normal runs, across all thresholds.
- **Operating point: the best recall at precision >= 0.80**, chosen on validation. At least 4 in 5 alerts must be real failures, so technicians aren't sent out on false alarms.

Every candidate is scored on the **validation** set only; the test set stays locked until the deployed model is evaluated. AutoML has to beat two simple baselines:

| Model | Kind | Validation AP | Recall at precision >= 0.80 |
|---|---|---|---|
| No-skill (same score for every row) | baseline | 0.034 | 0.00 |
| Logistic regression (standardized features) | baseline | 0.405 | 0.16 |
| Random Forest | AutoML | 0.700 | 0.54 |
| XGBoost | AutoML | 0.721 | 0.57 |
| **LightGBM (selected)** | AutoML | **0.760** | 0.53 |

**Baseline gate:** the pipeline refuses to register a model whose validation AP does not beat the best baseline. Here LightGBM beats logistic regression by +0.354 AP.
The non-linear models win because failures follow interaction rules, such as a small air/process temperature gap at low speed, or high torque combined with high tool wear. A linear model can't represent those.
All five runs are logged as nested MLflow runs (`kind` = `baseline` or `automl`) and written to `automl_leaderboard.csv`. FLAML's own per-trial MLflow logging is turned off, so each pipeline run creates exactly 6 MLflow runs.

## Run
Open `ai4i_final_project.ipynb` in Colab (CPU), or locally with Python 3.13:
```bash
pip install -r requirements.txt
python src/flow.py          # the Prefect flow: train, register, serve, evaluate clean + 4 fault scenarios (~2-3 min)
python src/eda.py           # EDA figures in assets/
mlflow ui --backend-store-uri sqlite:///ai4i_artifacts/mlflow.db   # runs + registry at http://127.0.0.1:5000
```
`python src/pipeline.py` still works; it runs the same flow.

### Prefect dashboard and schedule
Without a Prefect server, `python src/flow.py` starts a temporary one for the run. To keep run history and see the flow graph:
```bash
prefect server start                                     # terminal 1, dashboard at http://127.0.0.1:4200
export PREFECT_API_URL=http://127.0.0.1:4200/api         # terminal 2 (PowerShell: $env:PREFECT_API_URL="...")
python src/flow.py                                       # one run, visible in the dashboard
python src/flow.py --cron "0 6 * * 1"                    # or: serve it as a weekly retrain (Mondays 06:00)
```
While the scheduled process runs, you can also trigger a run from the dashboard (Deployments -> `scheduled-retrain` -> Run) or with `prefect deployment run 'ai4i-training-pipeline/scheduled-retrain'`.

### Flow and code layout
`ingest` (2 retries) -> `validate-schema` -> `split` -> `train-and-select` -> `register-model` -> `deploy-api` -> `build-reference` -> `monitor-batch` x5 (clean + 4 simulated faults)

| Module | Stage |
|---|---|
| `src/config.py` | Settings: schema, paths, MLflow names |
| `src/data.py` | Ingest, schema validation, split, feature encoding |
| `src/training.py` | Baselines + FLAML AutoML, alert threshold, baseline gate |
| `src/registry.py` | MLflow tracking, Model Registry, semantic versioning, promotion gate |
| `src/deployment.py` | Start/stop the FastAPI service |
| `src/serve.py` | The FastAPI app (`/health`, `/predict`) |
| `src/export_model.py` | Export the champion to `docker/model/` for the Docker image |
| `src/check_api.py` | Send the test set + faults to any running API (e.g. the container) |
| `src/monitoring.py` | Production validation, drift + performance alerts, the 5 scenarios |
| `src/flow.py` | The Prefect flow wiring the stages together |

Pre-generated reports and metrics from our run are in `reports/`. Outputs land in `ai4i_artifacts/` (`mlflow.db` tracking + registry database, `mlartifacts/` model files, one `<scenario>_monitoring.html` drift report per scenario, `demo_metrics.csv`, `drift_scores.csv`).
The flow stops the API server when monitoring finishes. The notebook keeps it running for the demo cells and stops it when the kernel shuts down.

## Model Registry
Each pipeline run registers the winning model as a new version of `ai4i-failure-classifier`, with its input schema and these tags: `semver`, `threshold`, `algorithm`, `features`, `config`, `validation_ap` and `validation_recall`.

| Change vs. the previous registered version | Version bump | Example |
|---|---|---|
| Input features changed (breaks API callers) | MAJOR | 1.4.2 → 2.0.0 |
| Different algorithm or hyperparameters | MINOR | 1.4.2 → 1.5.0 |
| Same algorithm and hyperparameters, retrained | PATCH | 1.4.2 → 1.4.3 |

**Promotion gate:** the new version gets the `@champion` alias only if its validation AP is at least the current champion's. The API serves whichever version holds `@champion` and reports it in `/health` and every `/predict` response (`model_version`, `semver`, `run_id`, `threshold`).

## Docker
The API also ships as a container image with the `@champion` model inside it:
```bash
python src/export_model.py                         # champion from the registry -> docker/model/ (run the pipeline first)
docker build -t ai4i-api .                         # python:3.13-slim + serving libraries, ~820 MB
docker run --rm -d -p 8000:8000 --name ai4i-api ai4i-api
curl http://localhost:8000/health                  # or open http://localhost:8000/docs
python src/check_api.py --url http://localhost:8000   # clean + 4 faults through the container
docker stop ai4i-api
```
- **Model inside the image, not mounted.** `export_model.py` copies the champion's MLflow model folder (`model.pkl`, `MLmodel`, `requirements.txt` with the exact training versions) plus `serving.json` (version, semver, run id, threshold). The registry's paths are Windows/host file paths a Linux container can't open, and a self-contained image is what a production deploy would ship.
- **Serving only.** The image installs the model's pinned libraries plus FastAPI, uvicorn and `mlflow-skinny` (MLflow's loader without the server, UI and database). FLAML, Prefect and Evidently stay out.
- **Same results.** `check_api.py` against the container gives the same numbers as the pipeline: clean AP 0.783, recall 0.559; Celsius AP 0.527.
- Runs as a non-root user and has a Docker `HEALTHCHECK` on `/health`.

The pipeline itself still starts the API with uvicorn (no Docker needed); `serve.py` loads from the registry by default, or from a bundle when `MODEL_DIR` is set.

## Monitoring and alerts
Each production batch goes through the deployed API and gets two checks. Everything is logged to the served model's MLflow run (`<scenario>_*` metrics, a `<scenario>_drifted_columns` tag and the HTML report).

| Alert | Needs labels? | Rule |
|---|---|---|
| **Drift alert** | No, fires as soon as the batch is scored | Any of the 8 monitored columns (6 inputs, failure score, prediction) fails its Evidently drift test against a training reference |
| **Performance alert** | Yes, runs once ground truth arrives | AP or recall falls more than 0.10 below the served model's validation results (AP 0.760, recall 0.529). 0.10 is ~1.5 standard errors of recall with ~68 failures per batch |

We don't use Evidently's dataset-level verdict, because it needs at least 50% of columns to drift and would miss a fault in one or two sensors.

## Drift simulation results (held-out test, 2,000 rows per batch)
`src/monitoring.py` builds each batch from the locked test set (`SCENARIOS`):

| Scenario | What changes | AP | Recall | Predicted failure rate | Drifted columns | Drift alert | Performance alert |
|---|---|---|---|---|---|---|---|
| `clean` | Nothing | 0.783 | 0.559 | 2.2% | none | – | – |
| `celsius_units` | Air and process temperature sent in °C instead of K | 0.527 | 0.324 | 1.2% | `air_temp_k`, `process_temp_k` | **yes** | **yes** |
| `swapped_columns` | Speed and torque fields swapped upstream | 0.118 | 1.000 | 100% | `speed_rpm`, `torque_nm`, `failure_score`, `predicted_failure` | **yes** | **yes** |
| `high_tool_wear` | Real test rows re-sampled toward worn tools (labels stay true) | 0.802 | 0.490 | 2.8% | `tool_wear_min`, `failure_score` | **yes** | – |
| `concept_drift` | Same inputs; overstrain now fails at 90% of the old wear × torque limits (+28 failures) | 0.754 | 0.396 | 2.2% | none | – | **yes** |

What each scenario shows:
- **Unit and schema errors (`celsius_units`, `swapped_columns`)** trip both alerts. The model never crashes; it just gives wrong answers. With swapped columns it flags every machine as failing, which would send technicians to all 2,000 machines.
- **Drift is not always damage (`high_tool_wear`).** The inputs shift a lot, but the model still works (AP 0.802), because worn tools are inside its training range. The drift alert says "look at this", not "retrain now".
- **Concept drift is invisible to data-drift monitoring (`concept_drift`).** The inputs are identical to the clean batch, so no column drifts. Only the label-based performance alert catches it: recall falls from 0.559 to 0.396, because the model misses the new, earlier overstrain failures.

`demo_metrics.csv` has the full metrics per scenario and `drift_scores.csv` the drift score per column. Evidently's overall dataset-drift verdict stays "not detected" for the Celsius batch (2 of 8 columns = 25%, below its 50% rule), which is why the alert uses per-column tests.

AutoML winner: LightGBM (validation AP 0.760 vs XGBoost 0.721, Random Forest 0.700; best baseline 0.405).

Optional experiment (validation only): adding `temperature_gap = process - air` and `power = torque * angular speed` lifts validation AP to 0.819, and dropping absolute temperatures makes the model immune to the unit error.

## Tests and CI
```bash
pip install -r requirements-dev.txt
pytest                      # 50 tests, about 1 minute; no internet needed
```
The tests use synthetic AI4I-shaped data (same columns, two of the real failure rules) and a throwaway MLflow store per test, so they never touch `ai4i_artifacts/` or download the dataset. FLAML is replaced by a fixed model in the training tests; the real 60-second search runs only in the full pipeline.

| Test file | What it checks |
|---|---|
| `tests/test_data.py` | Download + sha256, schema validation rejects missing columns / NaNs / unknown types / non-binary target / Celsius temperatures, no failure-flag leakage, 60/20/20 stratified and reproducible split |
| `tests/test_training.py` | Threshold = highest recall at precision >= 0.80, no-skill AP = failure rate, nested MLflow runs, baseline gate rejects a no-skill model |
| `tests/test_registry.py` | Semver rules (MAJOR / MINOR / PATCH), promotion gate keeps the better champion, numbering continues after a rejected version |
| `tests/test_serve.py` | `/health` and `/predict` serve the `@champion` version with its threshold; invalid rows and empty batches get HTTP 422. Each test runs twice: model from the registry and from an exported bundle (the Docker path) |
| `tests/test_monitoring.py` | Each fault scenario changes exactly what it claims, Evidently flags the Celsius temperatures and not an identical batch, performance alert tolerance, one full batch evaluation logged to MLflow |
| `tests/test_flow.py` | The Prefect flow and its eight tasks are defined and named as expected |

GitHub Actions (`.github/workflows/tests.yml`) runs two jobs for every pull request and every push to `main`: `pytest` (the suite on Python 3.13) and `docker` (builds the image with a small synthetic model from `tests/make_test_bundle.py`, starts the container, and checks `/health`, `/predict` and a 422 on an empty batch).

## Team contributions
| Member | Part |
|---|---|
| _Name 1_ | Dataset, EDA, train/val/test split |
| _Name 2_ | Metric, FLAML AutoML, MLflow tracking |
| _Name 3_ | FastAPI deployment, test inference |
| _Name 4_ | Evidently monitoring, drift scenarios, slides, video demo |

(Edit names to match your group.)
