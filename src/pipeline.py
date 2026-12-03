# %% [markdown]
# # AI4I 2020 predictive maintenance: AutoML -> deploy -> monitor -> drift test
# Run top to bottom in Colab (CPU) or locally (`pip install -r requirements.txt`).

# %% 1. Data, split (60/20/20 stratified), EDA summary
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import matplotlib.pyplot as plt
import pandas as pd
import requests
from sklearn.model_selection import train_test_split

SEED = 42
DATA_URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
TARGET = "machine_failure"
SENSOR_COLUMNS = {"Air temperature [K]": "air_temp_k", "Process temperature [K]": "process_temp_k",
                  "Rotational speed [rpm]": "speed_rpm", "Torque [Nm]": "torque_nm",
                  "Tool wear [min]": "tool_wear_min"}
FEATURES = ["product_type", *SENSOR_COLUMNS.values()]
r = requests.get(DATA_URL, timeout=60); r.raise_for_status()
with ZipFile(BytesIO(r.content)) as z:
    raw = pd.read_csv(z.open("ai4i2020.csv"))
data = raw.rename(columns={"Machine failure": TARGET, "Type": "product_type", **SENSOR_COLUMNS})[FEATURES + [TARGET]].copy()
assert len(data) == 10_000 and not data.isna().any().any()
development, test = train_test_split(data, test_size=0.20, random_state=SEED, stratify=data[TARGET])
train, validation = train_test_split(development, test_size=0.25, random_state=SEED, stratify=development[TARGET])
print(pd.DataFrame({n: {"rows": len(p), "failures": p[TARGET].sum(), "rate": p[TARGET].mean()}
                    for n, p in {"full": data, "train": train, "validation": validation, "test": test}.items()}).T)

# %% 2. Metric + FLAML AutoML + MLflow tracking
# Metric: average precision (PR-AUC) because only 3.4% of rows are failures; the alert
# threshold is the highest-recall cutoff on validation with precision >= 0.80.
import json, mlflow, numpy as np
from flaml import AutoML
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from sklearn.metrics import average_precision_score, precision_recall_curve

# MLflow needs a database backend (SQLite here) for the Model Registry; the file store has none.
ROOT = Path("ai4i_artifacts").resolve(); ROOT.mkdir(exist_ok=True)
TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
EXPERIMENT = "AI4I predictive maintenance"
MODEL_NAME = "ai4i-failure-classifier"   # registered model name
SERVING_ALIAS = "champion"               # the API always serves the version holding this alias
mlflow.set_tracking_uri(TRACKING_URI)
if mlflow.get_experiment_by_name(EXPERIMENT) is None:   # keep artifacts inside ai4i_artifacts/
    mlflow.create_experiment(EXPERIMENT, artifact_location=(ROOT / "mlartifacts").as_uri())
mlflow.set_experiment(EXPERIMENT)
client = MlflowClient()

def encode_features(frame):
    out = frame[FEATURES].copy()
    out["product_type"] = out["product_type"].map({"L": 0, "M": 1, "H": 2})
    if out.isna().any().any():
        raise ValueError("Missing values or unknown product type.")
    return out

X_train, X_valid = encode_features(train), encode_features(validation)
y_train, y_valid = train[TARGET], validation[TARGET]

def choose_threshold(labels, scores, target_precision=0.80):
    p, rc, th = precision_recall_curve(labels, scores)
    ok = np.flatnonzero(p[:-1] >= target_precision)
    if not len(ok):
        raise RuntimeError("No threshold reached the target precision.")
    b = max(ok, key=lambda i: (rc[i], p[i], th[i]))
    return float(th[b]), float(p[b]), float(rc[b])

def recall_at_precision(labels, scores, target_precision=0.80):
    """Recall at the best threshold with precision >= target; 0.0 if no threshold reaches it."""
    try:
        return choose_threshold(labels, scores, target_precision)[2]
    except RuntimeError:
        return 0.0

# Baselines: the bar AutoML has to clear. Scored on validation only; the test set stays locked.
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASELINES = {
    # Same score for every row (the training failure rate): its AP equals the failure rate, ~0.034.
    "no_skill": DummyClassifier(strategy="prior"),
    # Simple, interpretable linear model on standardized features.
    "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
}

def current_champion():
    """Registry version that currently holds the serving alias, or None on the first run."""
    try:
        return client.get_model_version_by_alias(MODEL_NAME, SERVING_ALIAS)
    except MlflowException:
        return None

def latest_version():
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

with mlflow.start_run(run_name="FLAML model selection") as run:
    run_id = run.info.run_id
    candidates, configs, results = {}, {}, []
    for name, baseline in BASELINES.items():
        with mlflow.start_run(run_name=f"baseline: {name}", nested=True) as trial:
            baseline.fit(X_train, y_train)
            scores = baseline.predict_proba(X_valid)[:, 1]
            score, r80 = average_precision_score(y_valid, scores), recall_at_precision(y_valid, scores)
            mlflow.log_params({"algorithm": name, "kind": "baseline"})
            mlflow.log_metrics({"validation_ap": score, "validation_recall_at_p80": r80})
            results.append({"algorithm": name, "kind": "baseline", "validation_ap": score,
                            "validation_recall_at_p80": r80, "mlflow_run_id": trial.info.run_id})
    for algo in ["lgbm", "xgboost", "rf"]:
        with mlflow.start_run(run_name=algo, nested=True) as trial:
            search = AutoML()
            search.fit(X_train=X_train, y_train=y_train, X_val=X_valid, y_val=y_valid,
                       task="classification", metric="ap", eval_method="holdout",
                       estimator_list=[algo], time_budget=20, max_iter=12, n_jobs=2,
                       seed=SEED, retrain_full=False, verbose=0)
            cand = search.model.estimator
            scores = cand.predict_proba(X_valid)[:, 1]
            score, r80 = average_precision_score(y_valid, scores), recall_at_precision(y_valid, scores)
            mlflow.log_params({"algorithm": algo, "kind": "automl", **search.best_config})
            mlflow.log_metrics({"validation_ap": score, "validation_recall_at_p80": r80})
            candidates[algo], configs[algo] = cand, search.best_config
            results.append({"algorithm": algo, "kind": "automl", "validation_ap": score,
                            "validation_recall_at_p80": r80, "mlflow_run_id": trial.info.run_id})
    leaderboard = pd.DataFrame(results).sort_values("validation_ap", ascending=False, ignore_index=True)
    winner = leaderboard[leaderboard["kind"] == "automl"].iloc[0]["algorithm"]; model = candidates[winner]
    best_baseline = leaderboard[leaderboard["kind"] == "baseline"].iloc[0]
    valid_scores = model.predict_proba(X_valid)[:, 1]
    threshold, val_p, val_r = choose_threshold(y_valid, valid_scores)
    val_ap = average_precision_score(y_valid, valid_scores)

    # Baseline gate: never register a model that does not beat the best simple baseline.
    if val_ap <= best_baseline["validation_ap"]:
        raise RuntimeError(f"AutoML winner {winner} (validation AP {val_ap:.3f}) does not beat baseline "
                           f"{best_baseline['algorithm']} (AP {best_baseline['validation_ap']:.3f}); not registering it.")
    mlflow.log_metrics({"best_baseline_ap": best_baseline["validation_ap"],
                        "ap_lift_over_baseline": val_ap - best_baseline["validation_ap"]})
    mlflow.set_tag("best_baseline", best_baseline["algorithm"])
    mlflow.log_params({"algorithm": winner, "seed": SEED, "selection_metric": "average_precision", "threshold": threshold})
    mlflow.log_metrics({"validation_ap": val_ap, "validation_precision": val_p, "validation_recall": val_r})
    leaderboard.to_csv(ROOT / "automl_leaderboard.csv", index=False)
    mlflow.log_artifact(str(ROOT / "automl_leaderboard.csv"))

    # Model Registry: log the winner as a new version of MODEL_NAME, with its input/output schema.
    champion = current_champion()
    feature_tag = ",".join(FEATURES)
    config_tag = json.dumps({"algorithm": winner, **configs[winner]}, sort_keys=True)
    semver = next_semver(latest_version(), feature_tag, config_tag)
    info = mlflow.sklearn.log_model(model, artifact_path="model", registered_model_name=MODEL_NAME,
                                    signature=infer_signature(X_train, model.predict(X_train)),
                                    input_example=X_train.head(3))
    version = info.registered_model_version
    for key, value in {"semver": semver, "threshold": threshold, "algorithm": winner, "features": feature_tag,
                       "config": config_tag, "validation_ap": val_ap}.items():
        client.set_model_version_tag(MODEL_NAME, version, key, str(value))
    client.update_model_version(MODEL_NAME, version, description=f"v{semver}: {winner}, validation AP {val_ap:.3f}")
    mlflow.set_tag("model_semver", semver)

    # Promotion gate: the new version becomes the champion only if it is at least as good on validation.
    if champion is None or val_ap >= float(champion.tags["validation_ap"]):
        client.set_registered_model_alias(MODEL_NAME, SERVING_ALIAS, version)
        print(f"Registered {MODEL_NAME} v{version} (semver {semver}) and promoted it to @{SERVING_ALIAS}")
    else:
        print(f"Registered {MODEL_NAME} v{version} (semver {semver}); kept v{champion.version} as "
              f"@{SERVING_ALIAS} (validation AP {val_ap:.3f} < {float(champion.tags['validation_ap']):.3f})")
served = current_champion()   # the version the API will load
print(leaderboard.drop(columns="mlflow_run_id").round(4).to_string())
print(f"Selected {winner} | run {run_id} | threshold {threshold:.3f} | validation AP {val_ap:.3f} vs best baseline "
      f"{best_baseline['algorithm']} {best_baseline['validation_ap']:.3f} (+{val_ap - best_baseline['validation_ap']:.3f})")

# %% 3. Deploy: FastAPI service (src/serve.py) on a free local port
import atexit, os, shutil, socket, subprocess, sys, time
shutil.copy("src/serve.py" if Path("src/serve.py").exists() else "serve.py", ROOT / "serve.py")
# The API loads models:/MODEL_NAME@SERVING_ALIAS from the registry, not a pickle on disk.
server_env = {**os.environ, "MLFLOW_TRACKING_URI": TRACKING_URI, "MODEL_NAME": MODEL_NAME, "MODEL_ALIAS": SERVING_ALIAS}
if "server" in globals() and server.poll() is None:
    server.terminate(); server.wait(timeout=15)
with socket.socket() as s:
    s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
API = f"http://127.0.0.1:{port}"
with (ROOT / "server.log").open("w") as log:
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "serve:app", "--host", "127.0.0.1", "--port", str(port)],
                              cwd=ROOT, env=server_env, stdout=log, stderr=subprocess.STDOUT)

def stop_server(proc=server):
    """Shut the API down when Python exits, so no orphan uvicorn keeps the port and files locked."""
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()

atexit.register(stop_server)
for _ in range(80):
    if server.poll() is not None:
        raise RuntimeError((ROOT / "server.log").read_text())
    try:
        health = requests.get(f"{API}/health", timeout=1).json()
        assert health["model_version"] == served.version, health
        break
    except requests.RequestException:
        time.sleep(0.25)
else:
    server.terminate(); raise TimeoutError("server did not start")
print("FastAPI ready at", API, health)

# %% 4. Clean test via the deployed endpoint + Evidently monitoring (data drift)
from evidently import Report
from evidently.presets import DataDriftPreset
from sklearn.metrics import confusion_matrix, precision_score, recall_score

def infer(frame):
    resp = requests.post(f"{API}/predict", json={"rows": frame[FEATURES].to_dict("records")}, timeout=45)
    resp.raise_for_status(); out = resp.json()
    assert out["model_version"] == served.version and len(out["scores"]) == len(frame)
    return out

def monitoring_frame(frame, preds):
    return frame[FEATURES].reset_index(drop=True).assign(failure_score=preds["scores"], predicted_failure=preds["predictions"])

def drifted_columns(report):
    """Columns whose per-column Evidently drift test failed.

    Alert rule: raise an alert if ANY monitored column drifts. Evidently's dataset-level verdict
    needs >= 50% of columns to drift, which misses a fault in one sensor (e.g. 2 of 8 columns).
    Evidently chooses the test and threshold per column (K-S / Wasserstein / Jensen-Shannon).
    """
    return [t["metric_config"]["params"]["column"] for t in report.dict()["tests"]
            if t["metric_config"]["params"]["type"].endswith("ValueDrift") and t["status"] == "FAIL"]

def evaluate_batch(name, frame, labels, reference):
    preds = infer(frame); scores, dec = preds["scores"], preds["predictions"]
    tn, fp, fn, tp = confusion_matrix(labels, dec, labels=[0, 1]).ravel()
    report = Report([DataDriftPreset()], include_tests=True).run(
        current_data=monitoring_frame(frame, preds), reference_data=reference)
    drifted = drifted_columns(report)
    metrics = {"average_precision": average_precision_score(labels, scores),
               "precision": precision_score(labels, dec, zero_division=0),
               "recall": recall_score(labels, dec, zero_division=0),
               "predicted_failure_rate": float(np.mean(dec)),
               "true_positives": int(tp), "false_positives": int(fp), "false_negatives": int(fn), "true_negatives": int(tn),
               "drifted_columns": len(drifted), "drift_alert": int(bool(drifted))}
    path = ROOT / f"{name}_monitoring.html"; report.save_html(str(path))
    with mlflow.start_run(run_id=served.run_id):   # monitoring results go on the served model's run
        mlflow.log_metrics({f"{name}_{k}": v for k, v in metrics.items()})
        mlflow.set_tag(f"{name}_drifted_columns", ", ".join(drifted) or "none")
        mlflow.log_artifact(str(path), artifact_path="monitoring")
    if drifted:
        print(f"ALERT [{name}]: drift detected in {len(drifted)} column(s): {', '.join(drifted)}")
    else:
        print(f"OK [{name}]: no column drift detected")
    return metrics, report

reference_rows = train.sample(n=len(test), random_state=SEED)
reference = monitoring_frame(reference_rows, infer(reference_rows))
clean_metrics, clean_report = evaluate_batch("clean", test, test[TARGET], reference)
print(pd.DataFrame([clean_metrics], index=["Clean test"]).round(4))

# %% 5. Changed test: Celsius values sent where Kelvin is expected (2 features changed)
changed_test = test.copy()
TEMPS = ["air_temp_k", "process_temp_k"]
changed_test[TEMPS] = changed_test[TEMPS] - 273.15
changed_metrics, changed_report = evaluate_batch("changed", changed_test, test[TARGET], reference)
comparison = pd.DataFrame([clean_metrics, changed_metrics], index=["Clean test", "Changed test"])
comparison.to_csv(ROOT / "demo_metrics.csv"); print(comparison.round(4))
# In Colab: display(clean_report); display(changed_report). Locally open ai4i_artifacts/*_monitoring.html
# Browse MLflow runs: mlflow ui --backend-store-uri ai4i_artifacts/mlruns
# The API server is stopped automatically when this script (or the notebook kernel) exits.
