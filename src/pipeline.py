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
import joblib, mlflow, numpy as np
from flaml import AutoML
from sklearn.metrics import average_precision_score, precision_recall_curve

ROOT = Path("ai4i_artifacts").resolve(); ROOT.mkdir(exist_ok=True)
mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
mlflow.set_experiment("AI4I predictive maintenance")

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

with mlflow.start_run(run_name="FLAML model selection") as run:
    run_id = run.info.run_id
    candidates, results = {}, []
    for algo in ["lgbm", "xgboost", "rf"]:
        with mlflow.start_run(run_name=algo, nested=True) as trial:
            search = AutoML()
            search.fit(X_train=X_train, y_train=y_train, X_val=X_valid, y_val=y_valid,
                       task="classification", metric="ap", eval_method="holdout",
                       estimator_list=[algo], time_budget=20, max_iter=12, n_jobs=2,
                       seed=SEED, retrain_full=False, verbose=0)
            cand = search.model.estimator
            score = average_precision_score(y_valid, cand.predict_proba(X_valid)[:, 1])
            mlflow.log_params({"algorithm": algo, **search.best_config})
            mlflow.log_metric("validation_ap", score)
            candidates[algo] = cand
            results.append({"algorithm": algo, "validation_ap": score, "mlflow_run_id": trial.info.run_id})
    leaderboard = pd.DataFrame(results).sort_values("validation_ap", ascending=False)
    winner = leaderboard.iloc[0]["algorithm"]; model = candidates[winner]
    valid_scores = model.predict_proba(X_valid)[:, 1]
    threshold, val_p, val_r = choose_threshold(y_valid, valid_scores)
    mlflow.log_params({"algorithm": winner, "seed": SEED, "selection_metric": "average_precision", "threshold": threshold})
    mlflow.log_metrics({"validation_ap": average_precision_score(y_valid, valid_scores),
                        "validation_precision": val_p, "validation_recall": val_r})
    leaderboard.to_csv(ROOT / "automl_leaderboard.csv", index=False)
    mlflow.log_artifact(str(ROOT / "automl_leaderboard.csv"))
    joblib.dump({"model": model, "threshold": threshold, "run_id": run_id}, ROOT / "model.joblib")
    mlflow.log_artifact(str(ROOT / "model.joblib"))
print(leaderboard); print(f"Selected {winner} | run {run_id} | threshold {threshold:.3f}")

# %% 3. Deploy: FastAPI service (src/serve.py) on a free local port
import atexit, shutil, socket, subprocess, sys, time
shutil.copy("src/serve.py" if Path("src/serve.py").exists() else "serve.py", ROOT / "serve.py")
if "server" in globals() and server.poll() is None:
    server.terminate(); server.wait(timeout=15)
with socket.socket() as s:
    s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
API = f"http://127.0.0.1:{port}"
with (ROOT / "server.log").open("w") as log:
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "serve:app", "--host", "127.0.0.1", "--port", str(port)],
                              cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)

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
        assert health["run_id"] == run_id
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
    assert out["run_id"] == run_id and len(out["scores"]) == len(frame)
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
    with mlflow.start_run(run_id=run_id):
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
