"""Drift scenarios, drift detection and the two alerts (src/monitoring.py)."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from evidently import Report
from evidently.presets import DataDriftPreset

import monitoring
from config import FEATURES, TARGET


@pytest.fixture
def test_set(splits):
    return splits[2].copy()


def _frame(rows, seed=0):
    """A monitoring frame (inputs + API score + decision) without calling an API."""
    scores = np.random.default_rng(seed).random(len(rows))
    return monitoring.monitoring_frame(rows, {"scores": scores, "predictions": (scores > 0.5).astype(int)})


# ---- the five scenarios ---------------------------------------------------------------------------

def test_clean_returns_test_set_unchanged(test_set):
    frame, labels = monitoring.clean(test_set)
    assert frame.equals(test_set[FEATURES]) and labels.equals(test_set[TARGET])


def test_celsius_units_shifts_only_temperatures(test_set):
    frame, labels = monitoring.celsius_units(test_set)
    assert np.allclose(frame[monitoring.TEMPS], test_set[monitoring.TEMPS] - 273.15)
    others = [c for c in FEATURES if c not in monitoring.TEMPS]
    assert frame[others].equals(test_set[others]) and labels.equals(test_set[TARGET])


def test_swapped_columns_swaps_speed_and_torque(test_set):
    frame, _ = monitoring.swapped_columns(test_set)
    assert np.array_equal(frame["speed_rpm"], test_set["torque_nm"])
    assert np.array_equal(frame["torque_nm"], test_set["speed_rpm"])


def test_high_tool_wear_resamples_real_rows_toward_worn_tools(test_set):
    frame, labels = monitoring.high_tool_wear(test_set)
    assert len(frame) == len(test_set)
    assert frame["tool_wear_min"].mean() > test_set["tool_wear_min"].mean() + 30
    # Labels belong to the resampled rows: every (inputs, label) pair exists in the test set.
    assert labels.equals(test_set.loc[frame.index, TARGET])
    frame_again, _ = monitoring.high_tool_wear(test_set)
    assert frame.index.equals(frame_again.index), "same seed, same batch"


def test_concept_drift_changes_labels_not_inputs(test_set):
    frame, labels = monitoring.concept_drift(test_set)
    assert frame.equals(test_set[FEATURES])
    original = test_set[TARGET]
    assert (labels >= original).all(), "concept drift only adds failures"
    assert labels.sum() > original.sum()


def test_scenarios_registry_lists_all_five():
    assert list(monitoring.SCENARIOS) == ["clean", "celsius_units", "swapped_columns",
                                          "high_tool_wear", "concept_drift"]


# ---- drift detection (real Evidently report) -----------------------------------------------------

def _report(reference, current):
    return Report([DataDriftPreset()], include_tests=True).run(current_data=current, reference_data=reference)


def test_no_drift_when_batch_matches_reference(splits):
    reference = _frame(splits[0].head(600))
    assert monitoring.drifted_columns(_report(reference, reference.copy())) == []


def test_celsius_batch_is_flagged_on_temperature_columns(splits):
    reference = _frame(splits[0].head(600))
    current = _frame(monitoring.celsius_units(splits[2])[0])
    report = _report(reference, current)
    drifted = monitoring.drifted_columns(report)
    assert set(monitoring.TEMPS) <= set(drifted)
    scores = monitoring.column_drift_scores(report)
    assert set(scores) == set(reference.columns)


# ---- performance alert ----------------------------------------------------------------------------

SERVED = SimpleNamespace(tags={"validation_ap": "0.80", "validation_recall": "0.60"}, version="1")


@pytest.mark.parametrize("metrics, alerts", [
    ({"average_precision": 0.78, "recall": 0.55}, set()),                     # within tolerance
    ({"average_precision": 0.65, "recall": 0.55}, {"average_precision"}),     # AP dropped > 0.10
    ({"average_precision": 0.65, "recall": 0.40}, {"average_precision", "recall"}),
])
def test_performance_drops(metrics, alerts):
    assert set(monitoring.performance_drops(metrics, SERVED)) == alerts


def test_performance_drops_skips_missing_recall_tag():
    served = SimpleNamespace(tags={"validation_ap": "0.80"})
    assert monitoring.performance_drops({"average_precision": 0.79, "recall": 0.0}, served) == {}


# ---- one full batch evaluation, with the API call faked -------------------------------------------

def test_evaluate_batch_raises_drift_alert_only(monkeypatch, mlflow_client, splits, tmp_path):
    def perfect_api(api_url, frame, expected_version):
        labels = splits[2].loc[frame.index, TARGET].to_numpy()
        return {"scores": labels * 0.9 + 0.05, "predictions": labels}

    monkeypatch.setattr(monitoring, "infer", perfect_api)
    monkeypatch.setattr(monitoring, "ARTIFACTS", tmp_path)
    import mlflow
    with mlflow.start_run() as run:
        pass
    served = SimpleNamespace(tags=SERVED.tags, version="1", run_id=run.info.run_id)
    reference = _frame(splits[0].head(600))
    frame, labels = monitoring.celsius_units(splits[2])

    metrics, drift_scores = monitoring.evaluate_batch("celsius_units", "http://unused", frame, labels,
                                                      reference, served)
    assert metrics["drift_alert"] == 1 and metrics["performance_alert"] == 0
    assert metrics["true_positives"] == labels.sum() and metrics["false_positives"] == 0
    assert (tmp_path / "celsius_units_monitoring.html").exists()
    logged = mlflow_client.get_run(run.info.run_id).data
    assert logged.metrics["celsius_units_drift_alert"] == 1
    assert "air_temp_k" in logged.tags["celsius_units_drifted_columns"]
    assert isinstance(pd.Series(drift_scores), pd.Series)
