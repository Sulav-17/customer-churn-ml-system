"""Model pipeline builders for churn classification."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from churn_prediction.feature_engineering.preprocessor import build_preprocessor


def build_logistic_regression_pipeline(
    random_seed: int = 42,
) -> Pipeline:
    """Build the Logistic Regression baseline pipeline."""

    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1_000,
                    class_weight="balanced",
                    random_state=random_seed,
                ),
            ),
        ]
    )


def build_random_forest_pipeline(
    random_seed: int = 42,
) -> Pipeline:
    """Build the initial Random Forest candidate pipeline."""

    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=random_seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def build_xgboost_pipeline(
    scale_pos_weight: float,
    random_seed: int = 42,
) -> Pipeline:
    """Build the initial XGBoost candidate pipeline."""

    if scale_pos_weight <= 0:
        raise ValueError("scale_pos_weight must be greater than zero.")

    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="logloss",
                    n_estimators=300,
                    learning_rate=0.05,
                    max_depth=4,
                    min_child_weight=1,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_lambda=1.0,
                    scale_pos_weight=scale_pos_weight,
                    tree_method="hist",
                    random_state=random_seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def build_candidate_pipelines(
    scale_pos_weight: float,
    random_seed: int = 42,
) -> dict[str, Pipeline]:
    """Build every model candidate using identical preprocessing."""

    return {
        "logistic_regression": build_logistic_regression_pipeline(
            random_seed=random_seed
        ),
        "random_forest": build_random_forest_pipeline(
            random_seed=random_seed
        ),
        "xgboost": build_xgboost_pipeline(
            scale_pos_weight=scale_pos_weight,
            random_seed=random_seed,
        ),
    }