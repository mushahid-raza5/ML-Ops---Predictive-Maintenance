"""Production validation: send batches to the deployed API, score them, and check drift with Evidently."""
import mlflow
import numpy as np
import requests
from evidently import Report
from evidently.presets import DataDriftPreset
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score

from config import ARTIFACTS, FEATURES, SEED, TARGET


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


def column_drift_scores(report):
    """{column: drift score} from the report. Evidently picks the method per column; see drifted_columns."""
    return {m["config"]["column"]: float(m["value"]) for m in report.dict()["metrics"]
            if m["config"]["type"].endswith("ValueDrift")}


# Performance alert (needs labels, so in production it runs once ground truth arrives, i.e. later than
# the drift check). It fires if AP or recall falls more than this far below the served model's
# validation results. 0.10 is ~1.5 standard errors of recall with ~68 failures per 2,000-row batch.
PERFORMANCE_TOLERANCE = 0.10


def performance_drops(metrics, served, tolerance=PERFORMANCE_TOLERANCE):
    """Metrics that fell more than `tolerance` below the served version's validation results."""
    expected = {"average_precision": served.tags.get("validation_ap"),
                "recall": served.tags.get("validation_recall")}   # versions registered before this tag: AP only
    return {k: (metrics[k], float(v)) for k, v in expected.items()
            if v is not None and metrics[k] < float(v) - tolerance}


def evaluate_batch(name, api_url, frame, labels, reference, served):
    """Score one batch through the API, check it for data drift and performance loss, log it all to MLflow.

    Two alerts:
      drift alert       - any monitored column drifts vs. the reference (no labels needed)
      performance alert - AP or recall drops more than PERFORMANCE_TOLERANCE below validation (needs labels)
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
               "failure_rate": float(np.mean(labels)),
               "predicted_failure_rate": float(np.mean(decisions)),
               "true_positives": int(tp), "false_positives": int(fp), "false_negatives": int(fn),
               "true_negatives": int(tn), "drifted_columns": len(drifted), "drift_alert": int(bool(drifted))}
    drops = performance_drops(metrics, served)
    metrics["performance_alert"] = int(bool(drops))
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
    if drops:
        details = ", ".join(f"{k} {got:.3f} vs validation {exp:.3f}" for k, (got, exp) in drops.items())
        print(f"ALERT [{name}]: performance dropped: {details}")
    else:
        print(f"OK [{name}]: performance within {PERFORMANCE_TOLERANCE} of validation")
    return metrics, column_drift_scores(report)


# ---- Production scenarios: the clean batch plus four simulated faults -----------------------------
# Each takes the held-out test set and returns (inputs sent to the API, true labels for those rows).

TEMPS = ["air_temp_k", "process_temp_k"]
# Overstrain failure (OSF) rule of the AI4I data: tool wear x torque above a limit per product type
# (min*Nm). The data confirms it: the smallest product among OSF rows is just above each limit.
OVERSTRAIN_LIMITS = {"L": 11_000, "M": 12_000, "H": 13_000}


def clean(test):
    """Baseline: the held-out test set as it is."""
    return test[FEATURES], test[TARGET]


def celsius_units(test):
    """Data drift, unit error: temperatures sent in Celsius where the model expects Kelvin."""
    frame = test[FEATURES].copy()
    frame[TEMPS] = frame[TEMPS] - 273.15
    return frame, test[TARGET]


def swapped_columns(test):
    """Data drift, schema error: an upstream change swaps the rotational-speed and torque fields."""
    frame = test[FEATURES].copy()
    frame[["speed_rpm", "torque_nm"]] = frame[["torque_nm", "speed_rpm"]].to_numpy()
    return frame, test[TARGET]


def high_tool_wear(test, seed=SEED):
    """Covariate shift: tools are replaced less often, so worn-tool runs dominate production.

    Re-samples real test rows (with replacement), weighted toward high tool wear, so the labels stay true.
    """
    weights = (test["tool_wear_min"] + 1) ** 2
    rows = test.sample(n=len(test), replace=True, weights=weights, random_state=seed)
    return rows[FEATURES], rows[TARGET]


def concept_drift(test, limit_factor=0.9):
    """Concept drift: the machines get more fragile. Overstrain now happens at 90% of the old limits,
    so some runs with the SAME inputs are now failures. Only the labels change, not the data."""
    strain = test["tool_wear_min"] * test["torque_nm"]
    limits = test["product_type"].map(OVERSTRAIN_LIMITS) * limit_factor
    labels = (test[TARGET].astype(bool) | (strain > limits)).astype(int)
    return test[FEATURES], labels


SCENARIOS = {"clean": clean, "celsius_units": celsius_units, "swapped_columns": swapped_columns,
             "high_tool_wear": high_tool_wear, "concept_drift": concept_drift}
