import numpy as np
import pandas as pd
import pytest

from churn_prediction.modelling.evaluate import (
    evaluate_classifier,
)
from churn_prediction.modelling.train import (
    build_logistic_regression_pipeline,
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
    pipeline = build_logistic_regression_pipeline()

    assert list(pipeline.named_steps) == [
        "preprocessor",
        "model",
    ]


def test_evaluate_classifier_calculates_metrics() -> None:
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
    features = pd.DataFrame(
        {
            "placeholder": [1, 2],
        }
    )
    target = pd.Series([0, 1])
    model = FixedProbabilityModel([0.20, 0.80])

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