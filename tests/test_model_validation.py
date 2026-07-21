"""Tests for out-of-fold probability generation."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import churn_prediction.modelling.validation as validation_module
from churn_prediction.modelling.validation import (
    generate_xgboost_oof_probabilities,
)


def build_lightweight_pipeline(
    scale_pos_weight: float,
    random_seed: int = 42,
) -> Pipeline:
    """Build a small classifier so validation tests stay fast."""

    if scale_pos_weight <= 0:
        raise ValueError(
            "scale_pos_weight must be greater than zero."
        )

    return Pipeline(
        steps=[
            (
                "classifier",
                LogisticRegression(
                    max_iter=500,
                    random_state=random_seed,
                ),
            ),
        ]
    )


def test_generate_oof_probabilities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every training row should receive one valid probability."""

    monkeypatch.setattr(
        validation_module,
        "build_xgboost_pipeline",
        build_lightweight_pipeline,
    )

    features = pd.DataFrame(
        {
            "signal": np.linspace(
                -3.0,
                3.0,
                60,
            ),
            "noise": [0, 1] * 30,
        },
        index=range(100, 160),
    )

    target = pd.Series(
        [0] * 30 + [1] * 30,
        index=features.index,
    )

    probabilities = generate_xgboost_oof_probabilities(
        features=features,
        target=target,
        cv_folds=5,
        random_seed=42,
    )

    assert len(probabilities) == len(features)
    assert probabilities.index.equals(
        features.index
    )
    assert probabilities.name == "churn_probability"
    assert probabilities.notna().all()
    assert probabilities.between(
        0,
        1,
    ).all()


def test_oof_probabilities_are_reproducible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same random seed should reproduce the same results."""

    monkeypatch.setattr(
        validation_module,
        "build_xgboost_pipeline",
        build_lightweight_pipeline,
    )

    features = pd.DataFrame(
        {
            "signal": np.linspace(
                -2.0,
                2.0,
                40,
            ),
            "noise": [0, 1] * 20,
        }
    )

    target = pd.Series(
        [0] * 20 + [1] * 20
    )

    first_result = generate_xgboost_oof_probabilities(
        features=features,
        target=target,
        cv_folds=4,
        random_seed=42,
    )

    second_result = generate_xgboost_oof_probabilities(
        features=features,
        target=target,
        cv_folds=4,
        random_seed=42,
    )

    assert np.allclose(
        first_result,
        second_result,
    )


def test_oof_probabilities_reject_mismatched_lengths() -> None:
    """Features and target must contain equal row counts."""

    features = pd.DataFrame(
        {
            "signal": [1, 2, 3, 4],
        }
    )

    target = pd.Series(
        [0, 1, 0]
    )

    with pytest.raises(
        ValueError,
        match="same number of rows",
    ):
        generate_xgboost_oof_probabilities(
            features=features,
            target=target,
        )


def test_oof_probabilities_reject_invalid_fold_count() -> None:
    """At least two folds are required."""

    features = pd.DataFrame(
        {
            "signal": [1, 2, 3, 4],
        }
    )

    target = pd.Series(
        [0, 0, 1, 1]
    )

    with pytest.raises(
        ValueError,
        match="at least 2",
    ):
        generate_xgboost_oof_probabilities(
            features=features,
            target=target,
            cv_folds=1,
        )