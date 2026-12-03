"""Model selection: simple baselines + FLAML AutoML, all tracked as nested MLflow runs.

Every candidate is scored on the validation set only; the test set is never used here.
Metric: average precision (PR-AUC), because only 3.4% of rows are failures. The alert threshold
is the highest-recall cutoff on validation with precision >= TARGET_PRECISION.
"""
import mlflow
import numpy as np
import pandas as pd
from flaml import AutoML
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import SEED, TARGET_PRECISION

AUTOML_ALGORITHMS = ["lgbm", "xgboost", "rf"]


def choose_threshold(labels, scores, target_precision=TARGET_PRECISION):
    """(threshold, precision, recall) with the highest recall among thresholds reaching target precision."""
    p, rc, th = precision_recall_curve(labels, scores)
    ok = np.flatnonzero(p[:-1] >= target_precision)
    if not len(ok):
        raise RuntimeError("No threshold reached the target precision.")
    b = max(ok, key=lambda i: (rc[i], p[i], th[i]))
    return float(th[b]), float(p[b]), float(rc[b])


def recall_at_precision(labels, scores, target_precision=TARGET_PRECISION):
    """Recall at the best threshold with precision >= target; 0.0 if no threshold reaches it."""
    try:
        return choose_threshold(labels, scores, target_precision)[2]
    except RuntimeError:
        return 0.0


def make_baselines():
    """The bar AutoML has to clear (fresh, unfitted estimators)."""
    return {
        # Same score for every row (the training failure rate): its AP equals the failure rate, ~0.034.
        "no_skill": DummyClassifier(strategy="prior"),
        # Simple, interpretable linear model on standardized features.
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    }


def _score(name, kind, estimator, X_valid, y_valid, run_id):
    scores = estimator.predict_proba(X_valid)[:, 1]
    ap, r80 = average_precision_score(y_valid, scores), recall_at_precision(y_valid, scores)
    mlflow.log_metrics({"validation_ap": ap, "validation_recall_at_p80": r80})
    return {"algorithm": name, "kind": kind, "validation_ap": ap, "validation_recall_at_p80": r80,
            "mlflow_run_id": run_id}


def select_model(X_train, y_train, X_valid, y_valid, leaderboard_path):
    """Fit baselines and AutoML candidates under one parent MLflow run and pick the winner.

    Returns a dict with the parent run id, the fitted winner, its config, threshold, validation
    metrics, the best baseline and the full leaderboard.
    Baseline gate: raises RuntimeError if the AutoML winner does not beat the best baseline.
    """
    with mlflow.start_run(run_name="FLAML model selection") as parent:
        rows, candidates, configs = [], {}, {}
        for name, baseline in make_baselines().items():
            with mlflow.start_run(run_name=f"baseline: {name}", nested=True) as trial:
                baseline.fit(X_train, y_train)
                mlflow.log_params({"algorithm": name, "kind": "baseline"})
                rows.append(_score(name, "baseline", baseline, X_valid, y_valid, trial.info.run_id))
        for algo in AUTOML_ALGORITHMS:
            with mlflow.start_run(run_name=algo, nested=True) as trial:
                search = AutoML()
                search.fit(X_train=X_train, y_train=y_train, X_val=X_valid, y_val=y_valid,
                           task="classification", metric="ap", eval_method="holdout",
                           estimator_list=[algo], time_budget=20, max_iter=12, n_jobs=2,
                           seed=SEED, retrain_full=False, verbose=0,
                           # We log params/metrics ourselves. FLAML's own MLflow logging adds a child run per
                           # trial and can race on the same tag ("UNIQUE constraint failed") under Prefect.
                           mlflow_logging=False)
                candidates[algo], configs[algo] = search.model.estimator, search.best_config
                mlflow.log_params({"algorithm": algo, "kind": "automl", **search.best_config})
                rows.append(_score(algo, "automl", candidates[algo], X_valid, y_valid, trial.info.run_id))

        leaderboard = pd.DataFrame(rows).sort_values("validation_ap", ascending=False, ignore_index=True)
        winner = leaderboard[leaderboard["kind"] == "automl"].iloc[0]["algorithm"]
        best_baseline = leaderboard[leaderboard["kind"] == "baseline"].iloc[0]
        model = candidates[winner]
        valid_scores = model.predict_proba(X_valid)[:, 1]
        val_ap = average_precision_score(y_valid, valid_scores)

        # Baseline gate: never register a model that does not beat the best simple baseline.
        # Checked before choosing the threshold: a weak model may not reach the target precision at all.
        if val_ap <= best_baseline["validation_ap"]:
            raise RuntimeError(f"AutoML winner {winner} (validation AP {val_ap:.3f}) does not beat baseline "
                               f"{best_baseline['algorithm']} (AP {best_baseline['validation_ap']:.3f}); "
                               "not registering it.")
        threshold, val_p, val_r = choose_threshold(y_valid, valid_scores)
        mlflow.log_params({"algorithm": winner, "seed": SEED, "selection_metric": "average_precision",
                           "threshold": threshold})
        mlflow.log_metrics({"validation_ap": val_ap, "validation_precision": val_p, "validation_recall": val_r,
                            "best_baseline_ap": best_baseline["validation_ap"],
                            "ap_lift_over_baseline": val_ap - best_baseline["validation_ap"]})
        mlflow.set_tag("best_baseline", best_baseline["algorithm"])
        leaderboard.to_csv(leaderboard_path, index=False)
        mlflow.log_artifact(str(leaderboard_path))

    return {"run_id": parent.info.run_id, "winner": winner, "model": model, "config": configs[winner],
            "threshold": threshold, "validation_ap": val_ap, "validation_recall": val_r, "best_baseline": best_baseline["algorithm"],
            "best_baseline_ap": float(best_baseline["validation_ap"]), "leaderboard": leaderboard}
