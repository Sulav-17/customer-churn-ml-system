from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass(frozen=True)
class ClassificationMetrics:
    """Store the main binary-classification evaluation metrics."""

    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    pr_auc: float
    true_negatives: int
    false_positives: int
    false_negatives: int
    true_positives: int
    threshold: float

    def to_dict(self) -> dict[str, float | int]:
        """Convert the metrics into a serializable dictionary."""

        return asdict(self)


def evaluate_classifier(
    model: Any,
    features: pd.DataFrame,
    target: pd.Series,
    threshold: float = 0.50,
) -> ClassificationMetrics:
    """Evaluate a trained classifier using probability predictions."""

    if not 0 < threshold < 1:
        raise ValueError("threshold must be between 0 and 1.")

    probabilities = np.asarray(
        model.predict_proba(features)
    )[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    true_negatives, false_positives, false_negatives, true_positives = (
        confusion_matrix(
            target,
            predictions,
            labels=[0, 1],
        ).ravel()
    )

    return ClassificationMetrics(
        accuracy=float(
            accuracy_score(target, predictions)
        ),
        precision=float(
            precision_score(
                target,
                predictions,
                zero_division=0,
            )
        ),
        recall=float(
            recall_score(
                target,
                predictions,
                zero_division=0,
            )
        ),
        f1=float(
            f1_score(
                target,
                predictions,
                zero_division=0,
            )
        ),
        roc_auc=float(
            roc_auc_score(target, probabilities)
        ),
        pr_auc=float(
            average_precision_score(
                target,
                probabilities,
            )
        ),
        true_negatives=int(true_negatives),
        false_positives=int(false_positives),
        false_negatives=int(false_negatives),
        true_positives=int(true_positives),
        threshold=threshold,
    )