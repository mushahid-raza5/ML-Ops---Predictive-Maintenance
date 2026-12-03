"""Threshold choice, baselines and the baseline gate (src/training.py).

FLAML is replaced by a fake that fits a fixed scikit-learn model, so the tests take seconds
instead of FLAML's 3 x 20 s search budget. The real search runs in the full pipeline.
"""
from types import SimpleNamespace

import mlflow
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_score

import data
import training
from config import TARGET


def test_choose_threshold_picks_highest_recall_meeting_precision():
    labels = [0, 0, 0, 1, 1, 1]
    scores = [0.1, 0.2, 0.7, 0.6, 0.8, 0.9]
    # cutoff 0.8 -> precision 1.0, recall 2/3; cutoff 0.6 -> precision 0.75, recall 1.0
    assert training.choose_threshold(labels, scores, 0.80) == pytest.approx((0.8, 1.0, 2 / 3))
    assert training.choose_threshold(labels, scores, 0.70) == pytest.approx((0.6, 0.75, 1.0))


def test_choose_threshold_raises_when_precision_unreachable():
    labels, scores = [1, 0, 0, 0], [0.1, 0.9, 0.8, 0.7]
    with pytest.raises(RuntimeError, match="target precision"):
        training.choose_threshold(labels, scores)
    assert training.recall_at_precision(labels, scores) == 0.0


def test_no_skill_baseline_ap_equals_failure_rate(splits):
    train, validation, _ = splits
    model = training.make_baselines()["no_skill"].fit(data.encode_features(train), train[TARGET])
    scores = model.predict_proba(data.encode_features(validation))[:, 1]
    assert average_precision_score(validation[TARGET], scores) == pytest.approx(validation[TARGET].mean())


def fake_automl(make_estimator):
    """Stand-in for flaml.AutoML with the attributes select_model uses."""
    class FakeAutoML:
        def fit(self, X_train, y_train, estimator_list, **_):
            self.model = SimpleNamespace(estimator=make_estimator().fit(X_train, y_train))
            self.best_config = {"n_estimators": 50, "searched": estimator_list[0]}
    return FakeAutoML


def _select(splits, tmp_path):
    train, validation, _ = splits
    return training.select_model(data.encode_features(train), train[TARGET],
                                 data.encode_features(validation), validation[TARGET],
                                 tmp_path / "leaderboard.csv")


def test_select_model_returns_gated_winner(monkeypatch, mlflow_client, splits, tmp_path):
    monkeypatch.setattr(training, "AutoML",
                        fake_automl(lambda: RandomForestClassifier(n_estimators=50, random_state=0)))
    selection = _select(splits, tmp_path)

    board = selection["leaderboard"]
    assert sorted(board["kind"]) == ["automl"] * 3 + ["baseline"] * 2
    assert board["validation_ap"].is_monotonic_decreasing
    assert selection["winner"] in training.AUTOML_ALGORITHMS
    assert selection["validation_ap"] > selection["best_baseline_ap"]
    assert (tmp_path / "leaderboard.csv").exists()

    # The chosen threshold really delivers the target precision on validation.
    _, validation, _ = splits
    scores = selection["model"].predict_proba(data.encode_features(validation))[:, 1]
    decisions = (scores >= selection["threshold"]).astype(int)
    assert precision_score(validation[TARGET], decisions) >= training.TARGET_PRECISION

    parent = mlflow_client.get_run(selection["run_id"])
    assert parent.data.metrics["validation_ap"] == pytest.approx(selection["validation_ap"])
    children = mlflow.search_runs(filter_string=f"tags.mlflow.parentRunId = '{selection['run_id']}'")
    assert len(children) == 5   # 2 baselines + 3 AutoML searches


def test_baseline_gate_rejects_model_no_better_than_baseline(monkeypatch, mlflow_client, splits, tmp_path):
    # A constant-score model has AP == failure rate, the same as the no-skill baseline.
    monkeypatch.setattr(training, "AutoML", fake_automl(lambda: DummyClassifier(strategy="prior")))
    with pytest.raises(RuntimeError, match="does not beat baseline"):
        _select(splits, tmp_path)
    assert not (tmp_path / "leaderboard.csv").exists()   # the gate fires before anything is saved
