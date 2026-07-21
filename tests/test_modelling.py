"""Tests for model training pipelines and evaluation."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from churn_prediction.modelling.evaluate import (
    evaluate_classifier,
)
from churn_prediction.modelling.train import (
    build_candidate_pipelines,
    build_logistic_regression_pipeline,
    build_random_forest_pipeline,
    build_xgboost_pipeline,
)


class FixedProbabilityModel:
    """Return predictable probabilities for evaluation tests."""

    def __init__(
        self,
        probabilities: list[float],
    ) -> None:
        self.probabilities = probabilities

    def predict_proba(
        self,
        features: pd.DataFrame,
    ) -> np.ndarray:
        positive = np.asarray(self.probabilities)
        negative = 1.0 - positive

        return np.column_stack(
            [negative, positive]
        )


def test_logistic_pipeline_contains_expected_steps() -> None:
    """Logistic Regression should use preprocessing and a classifier."""

    pipeline = build_logistic_regression_pipeline()

    assert isinstance(pipeline, Pipeline)
    assert list(pipeline.named_steps) == [
        "preprocessor",
        "classifier",
    ]


def test_logistic_pipeline_uses_expected_settings() -> None:
    """Logistic Regression should preserve its baseline settings."""

    pipeline = build_logistic_regression_pipeline(
        random_seed=42,
    )

    classifier = pipeline.named_steps["classifier"]

    assert isinstance(classifier, LogisticRegression)
    assert classifier.max_iter == 1_000
    assert classifier.class_weight == "balanced"
    assert classifier.random_state == 42


def test_random_forest_pipeline_contains_expected_steps() -> None:
    """Random Forest should use the shared preprocessing pipeline."""

    pipeline = build_random_forest_pipeline(
        random_seed=42,
    )

    assert isinstance(pipeline, Pipeline)
    assert list(pipeline.named_steps) == [
        "preprocessor",
        "classifier",
    ]


def test_random_forest_uses_expected_settings() -> None:
    """Random Forest should use the initial candidate settings."""

    pipeline = build_random_forest_pipeline(
        random_seed=42,
    )

    classifier = pipeline.named_steps["classifier"]

    assert isinstance(
        classifier,
        RandomForestClassifier,
    )
    assert classifier.n_estimators == 300
    assert classifier.min_samples_leaf == 2
    assert classifier.class_weight == "balanced"
    assert classifier.random_state == 42
    assert classifier.n_jobs == -1


def test_xgboost_pipeline_contains_expected_steps() -> None:
    """XGBoost should use the shared preprocessing pipeline."""

    pipeline = build_xgboost_pipeline(
        scale_pos_weight=2.5,
        random_seed=42,
    )

    assert isinstance(pipeline, Pipeline)
    assert list(pipeline.named_steps) == [
        "preprocessor",
        "classifier",
    ]


def test_xgboost_uses_expected_settings() -> None:
    """XGBoost should use the initial candidate settings."""

    pipeline = build_xgboost_pipeline(
        scale_pos_weight=2.5,
        random_seed=42,
    )

    classifier = pipeline.named_steps["classifier"]

    assert isinstance(classifier, XGBClassifier)

    parameters = classifier.get_params()

    assert parameters["objective"] == "binary:logistic"
    assert parameters["eval_metric"] == "logloss"
    assert parameters["n_estimators"] == 300
    assert parameters["learning_rate"] == pytest.approx(
        0.05
    )
    assert parameters["max_depth"] == 4
    assert parameters["min_child_weight"] == 1
    assert parameters["subsample"] == pytest.approx(
        0.8
    )
    assert parameters["colsample_bytree"] == pytest.approx(
        0.8
    )
    assert parameters["reg_lambda"] == pytest.approx(
        1.0
    )
    assert parameters["scale_pos_weight"] == pytest.approx(
        2.5
    )
    assert parameters["tree_method"] == "hist"
    assert parameters["random_state"] == 42
    assert parameters["n_jobs"] == -1


def test_xgboost_rejects_zero_scale_pos_weight() -> None:
    """A zero positive-class weight should be rejected."""

    with pytest.raises(
        ValueError,
        match="scale_pos_weight must be greater than zero",
    ):
        build_xgboost_pipeline(
            scale_pos_weight=0.0,
            random_seed=42,
        )


def test_xgboost_rejects_negative_scale_pos_weight() -> None:
    """A negative positive-class weight should be rejected."""

    with pytest.raises(
        ValueError,
        match="scale_pos_weight must be greater than zero",
    ):
        build_xgboost_pipeline(
            scale_pos_weight=-1.0,
            random_seed=42,
        )


def test_candidate_pipelines_returns_all_models() -> None:
    """The candidate collection should contain all models."""

    pipelines = build_candidate_pipelines(
        scale_pos_weight=2.5,
        random_seed=42,
    )

    assert set(pipelines) == {
        "logistic_regression",
        "random_forest",
        "xgboost",
    }


def test_candidate_pipelines_use_correct_classifiers() -> None:
    """Each candidate name should contain the correct model."""

    pipelines = build_candidate_pipelines(
        scale_pos_weight=2.5,
        random_seed=42,
    )

    logistic_classifier = pipelines[
        "logistic_regression"
    ].named_steps["classifier"]

    random_forest_classifier = pipelines[
        "random_forest"
    ].named_steps["classifier"]

    xgboost_classifier = pipelines[
        "xgboost"
    ].named_steps["classifier"]

    assert isinstance(
        logistic_classifier,
        LogisticRegression,
    )
    assert isinstance(
        random_forest_classifier,
        RandomForestClassifier,
    )
    assert isinstance(
        xgboost_classifier,
        XGBClassifier,
    )


def test_candidate_pipelines_use_same_random_seed() -> None:
    """All candidate models should use the supplied seed."""

    pipelines = build_candidate_pipelines(
        scale_pos_weight=2.5,
        random_seed=123,
    )

    logistic_classifier = pipelines[
        "logistic_regression"
    ].named_steps["classifier"]

    random_forest_classifier = pipelines[
        "random_forest"
    ].named_steps["classifier"]

    xgboost_classifier = pipelines[
        "xgboost"
    ].named_steps["classifier"]

    assert logistic_classifier.random_state == 123
    assert random_forest_classifier.random_state == 123

    assert (
        xgboost_classifier.get_params()["random_state"]
        == 123
    )


def test_candidate_pipelines_use_same_step_names() -> None:
    """All candidates should use identical pipeline structure."""

    pipelines = build_candidate_pipelines(
        scale_pos_weight=2.5,
        random_seed=42,
    )

    for pipeline in pipelines.values():
        assert isinstance(pipeline, Pipeline)
        assert list(pipeline.named_steps) == [
            "preprocessor",
            "classifier",
        ]


def test_evaluate_classifier_calculates_metrics() -> None:
    """Evaluation should calculate classification metrics."""

    features = pd.DataFrame(
        {
            "placeholder": [1, 2, 3, 4],
        }
    )
    target = pd.Series([0, 0, 1, 1])

    model = FixedProbabilityModel(
        [0.10, 0.60, 0.80, 0.40]
    )

    metrics = evaluate_classifier(
        model,
        features,
        target,
    )

    assert metrics.accuracy == pytest.approx(0.50)
    assert metrics.precision == pytest.approx(0.50)
    assert metrics.recall == pytest.approx(0.50)
    assert metrics.f1 == pytest.approx(0.50)

    assert metrics.true_negatives == 1
    assert metrics.false_positives == 1
    assert metrics.false_negatives == 1
    assert metrics.true_positives == 1

    assert 0 <= metrics.roc_auc <= 1
    assert 0 <= metrics.pr_auc <= 1


def test_evaluate_classifier_rejects_invalid_threshold() -> None:
    """Evaluation should reject thresholds outside 0 to 1."""

    features = pd.DataFrame(
        {
            "placeholder": [1, 2],
        }
    )
    target = pd.Series([0, 1])
    model = FixedProbabilityModel(
        [0.20, 0.80]
    )

    with pytest.raises(
        ValueError,
        match="between 0 and 1",
    ):
        evaluate_classifier(
            model,
            features,
            target,
            threshold=1.20,
        )