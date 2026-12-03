"""Prefect flow: the automated AI4I pipeline, one task per MLOps stage.

ingest -> validate-schema -> split -> train-and-select -> register-model -> deploy-api
       -> build-reference -> monitor-batch x5 (clean + 4 simulated faults, see monitoring.SCENARIOS)

Run once:             python src/flow.py
Run on a schedule:    python src/flow.py --cron "0 6 * * 1"   (needs a Prefect server; see README)
"""
import argparse

import mlflow
import pandas as pd
from prefect import flow, task
from prefect.cache_policies import NO_CACHE

import data
import deployment
import monitoring
import registry
import training
from config import ARTIFACTS, SEED, TARGET

# Tasks pass DataFrames, models and processes in memory; caching them would only hash large objects.
stage = task(cache_policy=NO_CACHE)


@task(name="ingest", retries=2, retry_delay_seconds=10, cache_policy=NO_CACHE)
def ingest():
    """Download the raw CSV (retried on network errors) and fingerprint it."""
    raw, sha256 = data.download_raw()
    print(f"Downloaded {len(raw):,} rows, sha256 {sha256[:12]}...")
    return raw, sha256


@stage(name="validate-schema")
def validate_schema(raw):
    """Fail the run before training if columns, types or sensor ranges are wrong."""
    summary = data.validate_raw(raw)
    print(f"Schema OK: {summary['rows']:,} rows, failure rate {summary['failure_rate']:.2%}")
    return data.prepare(raw)


@stage(name="split")
def split(prepared):
    """Stratified 60/20/20 split; the test set is only used after deployment."""
    train, validation, test = data.split(prepared)
    print(data.split_summary({"full": prepared, "train": train, "validation": validation, "test": test}).to_string())
    return train, validation, test


@stage(name="train-and-select")
def train_and_select(train, validation, data_sha256):
    """Baselines + FLAML AutoML on train, scored on validation, tracked in MLflow."""
    X_train, X_valid = data.encode_features(train), data.encode_features(validation)
    selection = training.select_model(X_train, train[TARGET], X_valid, validation[TARGET],
                                      ARTIFACTS / "automl_leaderboard.csv")
    with mlflow.start_run(run_id=selection["run_id"]):
        mlflow.log_params({"data_sha256": data_sha256, "train_rows": len(train), "validation_rows": len(validation)})
    print(selection["leaderboard"].drop(columns="mlflow_run_id").round(4).to_string())
    lift = selection["validation_ap"] - selection["best_baseline_ap"]
    print(f"Selected {selection['winner']} | threshold {selection['threshold']:.3f} | validation AP "
          f"{selection['validation_ap']:.3f} vs best baseline {selection['best_baseline']} "
          f"{selection['best_baseline_ap']:.3f} (+{lift:.3f})")
    return selection, X_train


@stage(name="register-model")
def register_model(client, selection, X_train):
    """New registry version with a semantic version; promoted to @champion if it passes the gate."""
    return registry.register_and_promote(client, selection, X_train)


@stage(name="deploy-api")
def deploy_api(served):
    """Start the FastAPI service on the @champion model and wait until it is healthy."""
    return deployment.start_api(served.version)


@stage(name="build-reference")
def build_reference(api_url, train, n_rows, served):
    """Monitoring baseline: a training sample scored by the deployed API."""
    rows = train.sample(n=n_rows, random_state=SEED)
    return monitoring.monitoring_frame(rows, monitoring.infer(api_url, rows, served.version))


@stage(name="monitor-batch", task_run_name="monitor-batch-{name}")
def monitor_batch(name, api_url, frame, labels, reference, served):
    """Score one production batch through the API; check it for data drift and performance loss."""
    return monitoring.evaluate_batch(name, api_url, frame, labels, reference, served)


@flow(name="ai4i-training-pipeline", log_prints=True)
def training_pipeline(keep_api_running: bool = False):
    """End-to-end pipeline. Returns a summary dict; set keep_api_running=True to leave the API up
    afterwards (e.g. for a live demo), otherwise it is stopped when monitoring finishes."""
    client = registry.setup_tracking()
    raw, data_sha256 = ingest()
    prepared = validate_schema(raw)
    train, validation, test = split(prepared)
    selection, X_train = train_and_select(train, validation, data_sha256)
    served = register_model(client, selection, X_train)
    proc, api_url = deploy_api(served)
    try:
        reference = build_reference(api_url, train, len(test), served)
        results, drift_scores = {}, {}
        for name, make_batch in monitoring.SCENARIOS.items():
            frame, labels = make_batch(test)
            results[name], drift_scores[name] = monitor_batch(name, api_url, frame, labels, reference, served)
    finally:
        if not keep_api_running:
            deployment.stop_api(proc)
    comparison = pd.DataFrame(results.values(), index=list(results))
    comparison.to_csv(ARTIFACTS / "demo_metrics.csv")
    drift_table = pd.DataFrame(drift_scores).T   # scenario x column drift score
    drift_table.to_csv(ARTIFACTS / "drift_scores.csv")
    with mlflow.start_run(run_id=served.run_id):
        mlflow.log_artifact(str(ARTIFACTS / "demo_metrics.csv"), artifact_path="monitoring")
        mlflow.log_artifact(str(ARTIFACTS / "drift_scores.csv"), artifact_path="monitoring")
    print(comparison[["average_precision", "recall", "failure_rate", "predicted_failure_rate",
                      "drifted_columns", "drift_alert", "performance_alert"]].round(3).to_string())
    return {"model_version": served.version, "semver": served.tags["semver"], "run_id": served.run_id,
            "leaderboard": selection["leaderboard"], "comparison": comparison, "drift_scores": drift_table,
            "api_url": api_url if keep_api_running else None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cron", help='serve the flow on a cron schedule, e.g. "0 6 * * 1" (Mondays 06:00)')
    args = parser.parse_args()
    if args.cron:
        training_pipeline.serve(name="scheduled-retrain", cron=args.cron)
    else:
        training_pipeline()
