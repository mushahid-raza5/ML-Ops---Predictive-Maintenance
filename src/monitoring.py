"""Production validation: send batches to the deployed API, score them, and check drift with Evidently."""
import mlflow
import numpy as np
import requests
from evidently import Report
from evidently.presets import DataDriftPreset
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score

from config import ARTIFACTS, FEATURES


def infer(api_url, frame, expected_version):
    """POST rows to /predict and check the response came from the expected registry version."""
    resp = requests.post(f"{api_url}/predict", json={"rows": frame[FEATURES].to_dict("records")}, timeout=45)
    resp.raise_for_status()
    out = resp.json()
    assert out["model_version"] == expected_version and len(out["scores"]) == len(frame)
    return out


def monitoring_frame(frame, preds):
    """Model inputs plus the API's score and decision: the columns Evidently compares."""
    return frame[FEATURES].reset_index(drop=True).assign(failure_score=preds["scores"],
                                                         predicted_failure=preds["predictions"])


def drifted_columns(report):
    """Columns whose per-column Evidently drift test failed.

    Alert rule: raise an alert if ANY monitored column drifts. Evidently's dataset-level verdict
    needs >= 50% of columns to drift, which misses a fault in one sensor (e.g. 2 of 8 columns).
    Evidently chooses the test and threshold per column (K-S / Wasserstein / Jensen-Shannon).
    """
    return [t["metric_config"]["params"]["column"] for t in report.dict()["tests"]
            if t["metric_config"]["params"]["type"].endswith("ValueDrift") and t["status"] == "FAIL"]


def evaluate_batch(name, api_url, frame, labels, reference, served):
    """Score one batch through the API, build its drift report, raise the alert, log it all to MLflow.

    Metrics and the HTML report go on the MLflow run of the served model version.
    """
    preds = infer(api_url, frame, served.version)
    scores, decisions = preds["scores"], preds["predictions"]
    tn, fp, fn, tp = confusion_matrix(labels, decisions, labels=[0, 1]).ravel()
    report = Report([DataDriftPreset()], include_tests=True).run(
        current_data=monitoring_frame(frame, preds), reference_data=reference)
    drifted = drifted_columns(report)
    metrics = {"average_precision": average_precision_score(labels, scores),
               "precision": precision_score(labels, decisions, zero_division=0),
               "recall": recall_score(labels, decisions, zero_division=0),
               "predicted_failure_rate": float(np.mean(decisions)),
               "true_positives": int(tp), "false_positives": int(fp), "false_negatives": int(fn),
               "true_negatives": int(tn), "drifted_columns": len(drifted), "drift_alert": int(bool(drifted))}
    path = ARTIFACTS / f"{name}_monitoring.html"
    report.save_html(str(path))
    with mlflow.start_run(run_id=served.run_id):
        mlflow.log_metrics({f"{name}_{k}": v for k, v in metrics.items()})
        mlflow.set_tag(f"{name}_drifted_columns", ", ".join(drifted) or "none")
        mlflow.log_artifact(str(path), artifact_path="monitoring")
    if drifted:
        print(f"ALERT [{name}]: drift detected in {len(drifted)} column(s): {', '.join(drifted)}")
    else:
        print(f"OK [{name}]: no column drift detected")
    return metrics


# ---- Simulated production faults -------------------------------------------------------------

TEMPS = ["air_temp_k", "process_temp_k"]


def celsius_fault(frame):
    """Sensor-unit fault: temperatures sent in Celsius where the model expects Kelvin (2 features changed)."""
    changed = frame.copy()
    changed[TEMPS] = changed[TEMPS] - 273.15
    return changed
