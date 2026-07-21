"""Training-only cross-validation comparison for churn models."""

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
)

from churn_prediction.modelling.train import (
    build_candidate_pipelines,
)

SCORING: dict[str, Any] = {
    "accuracy": "accuracy",
    "precision": make_scorer(
        precision_score,
        zero_division=0,
    ),
    "recall": make_scorer(
        recall_score,
        zero_division=0,
    ),
    "f1": make_scorer(
        f1_score,
        zero_division=0,
    ),
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}


@dataclass(frozen=True)
class ModelComparisonResult:
    """Store summarized cross-validation results for one model."""

    model_name: str
    accuracy_mean: float
    accuracy_std: float
    precision_mean: float
    precision_std: float
    recall_mean: float
    recall_std: float
    f1_mean: float
    f1_std: float
    roc_auc_mean: float
    roc_auc_std: float
    pr_auc_mean: float
    pr_auc_std: float
    fit_time_mean: float

    def to_dict(self) -> dict[str, str | float]:
        """Convert the comparison result into a dictionary."""

        return asdict(self)


def calculate_scale_pos_weight(
    target: pd.Series,
) -> float:
    """Calculate the negative-to-positive class ratio."""

    target_values = set(target.unique().tolist())

    if target_values != {0, 1}:
        raise ValueError(
            "Target must contain both binary classes: 0 and 1."
        )

    negative_count = int(target.eq(0).sum())
    positive_count = int(target.eq(1).sum())

    return negative_count / positive_count


def compare_candidate_models(
    features: pd.DataFrame,
    target: pd.Series,
    cv_folds: int = 5,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Compare model candidates using identical stratified folds."""

    if len(features) != len(target):
        raise ValueError(
            "Features and target must contain the same number of rows."
        )

    if cv_folds < 2:
        raise ValueError(
            "cv_folds must be at least 2."
        )

    scale_pos_weight = calculate_scale_pos_weight(
        target
    )

    smallest_class_size = int(
        target.value_counts().min()
    )

    if cv_folds > smallest_class_size:
        raise ValueError(
            "cv_folds cannot exceed the size of the smallest class."
        )

    candidates = build_candidate_pipelines(
        scale_pos_weight=scale_pos_weight,
        random_seed=random_seed,
    )

    cross_validation = StratifiedKFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=random_seed,
    )

    comparison_results: list[
        ModelComparisonResult
    ] = []

    for model_name, pipeline in candidates.items():
        scores = cross_validate(
            estimator=pipeline,
            X=features,
            y=target,
            scoring=SCORING,
            cv=cross_validation,
            n_jobs=1,
            return_train_score=False,
            error_score="raise",
        )

        comparison_results.append(
            ModelComparisonResult(
                model_name=model_name,
                accuracy_mean=_score_mean(
                    scores,
                    "test_accuracy",
                ),
                accuracy_std=_score_std(
                    scores,
                    "test_accuracy",
                ),
                precision_mean=_score_mean(
                    scores,
                    "test_precision",
                ),
                precision_std=_score_std(
                    scores,
                    "test_precision",
                ),
                recall_mean=_score_mean(
                    scores,
                    "test_recall",
                ),
                recall_std=_score_std(
                    scores,
                    "test_recall",
                ),
                f1_mean=_score_mean(
                    scores,
                    "test_f1",
                ),
                f1_std=_score_std(
                    scores,
                    "test_f1",
                ),
                roc_auc_mean=_score_mean(
                    scores,
                    "test_roc_auc",
                ),
                roc_auc_std=_score_std(
                    scores,
                    "test_roc_auc",
                ),
                pr_auc_mean=_score_mean(
                    scores,
                    "test_pr_auc",
                ),
                pr_auc_std=_score_std(
                    scores,
                    "test_pr_auc",
                ),
                fit_time_mean=_score_mean(
                    scores,
                    "fit_time",
                ),
            )
        )

    comparison_table = pd.DataFrame(
        [
            result.to_dict()
            for result in comparison_results
        ]
    )

    return comparison_table.sort_values(
        by=[
            "pr_auc_mean",
            "roc_auc_mean",
        ],
        ascending=[
            False,
            False,
        ],
    ).reset_index(drop=True)


def _score_mean(
    scores: dict[str, Any],
    score_name: str,
) -> float:
    """Calculate the average score across validation folds."""

    values = np.asarray(
        scores[score_name],
        dtype=float,
    )

    return float(values.mean())


def _score_std(
    scores: dict[str, Any],
    score_name: str,
) -> float:
    """Calculate score variation across validation folds."""

    values = np.asarray(
        scores[score_name],
        dtype=float,
    )

    return float(values.std())