from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from churn_prediction.features.preprocessor import build_preprocessor


def build_logistic_regression_pipeline(
    random_seed: int = 42,
) -> Pipeline:
    """Build the baseline churn classification pipeline."""

    return Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(),
            ),
            (
                "model",
                LogisticRegression(
                    max_iter=1_000,
                    class_weight="balanced",
                    random_state=random_seed,
                ),
            ),
        ]
    )