"""Tests for training-only model comparison."""

import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import churn_prediction.modelling.compare as comparison_module
from churn_prediction.modelling.compare import (
    calculate_scale_pos_weight,
    compare_candidate_models,
)


def build_lightweight_candidates(
    scale_pos_weight: float,
    random_seed: int = 42,
) -> dict[str, Pipeline]:
    """Build small models so comparison tests remain fast."""

    if scale_pos_weight <= 0:
        raise ValueError(
            "scale_pos_weight must be greater than zero."
        )

    return {
        "dummy": Pipeline(
            steps=[
                (
                    "classifier",
                    DummyClassifier(
                        strategy="prior",
                        random_state=random_seed,
                    ),
                ),
            ]
        ),
        "logistic": Pipeline(
            steps=[
                (
                    "classifier",
                    LogisticRegression(
                        random_state=random_seed,
                    ),
                ),
            ]
        ),
    }


def test_calculate_scale_pos_weight() -> None:
    """Class weight should equal negatives divided by positives."""

    target = pd.Series(
        [0, 0, 0, 0, 0, 0, 1, 1]
    )

    result = calculate_scale_pos_weight(target)

    assert result == pytest.approx(3.0)


def test_scale_pos_weight_requires_both_classes() -> None:
    """Class weighting should reject a one-class target."""

    target = pd.Series([0, 0, 0, 0])

    with pytest.raises(
        ValueError,
        match="both binary classes",
    ):
        calculate_scale_pos_weight(target)


def test_compare_candidate_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Comparison should return ranked validation results."""

    monkeypatch.setattr(
        comparison_module,
        "build_candidate_pipelines",
        build_lightweight_candidates,
    )

    features = pd.DataFrame(
        {
            "signal": list(range(40)),
            "noise": [0, 1] * 20,
        }
    )
    target = pd.Series(
        [0] * 20 + [1] * 20
    )

    results = compare_candidate_models(
        features=features,
        target=target,
        cv_folds=4,
        random_seed=42,
    )

    assert set(results["model_name"]) == {
        "dummy",
        "logistic",
    }

    assert len(results) == 2

    assert {
        "accuracy_mean",
        "precision_mean",
        "recall_mean",
        "f1_mean",
        "roc_auc_mean",
        "pr_auc_mean",
        "fit_time_mean",
    }.issubset(results.columns)

    assert (
        results.iloc[0]["pr_auc_mean"]
        >= results.iloc[-1]["pr_auc_mean"]
    )


def test_comparison_rejects_invalid_fold_count() -> None:
    """Cross-validation must use at least two folds."""

    features = pd.DataFrame(
        {
            "signal": [0, 1, 2, 3],
        }
    )
    target = pd.Series([0, 0, 1, 1])

    with pytest.raises(
        ValueError,
        match="at least 2",
    ):
        compare_candidate_models(
            features=features,
            target=target,
            cv_folds=1,
        )