"""Out-of-fold probability generation for model validation."""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from churn_prediction.modelling.compare import (
    calculate_scale_pos_weight,
)
from churn_prediction.modelling.train import (
    build_xgboost_pipeline,
)


def generate_xgboost_oof_probabilities(
    features: pd.DataFrame,
    target: pd.Series,
    cv_folds: int = 5,
    random_seed: int = 42,
) -> pd.Series:
    """Generate one unseen XGBoost probability for each training row."""

    if len(features) != len(target):
        raise ValueError(
            "Features and target must contain the same number of rows."
        )

    if len(features) == 0:
        raise ValueError(
            "Out-of-fold prediction requires at least one row."
        )

    if cv_folds < 2:
        raise ValueError(
            "cv_folds must be at least 2."
        )

    calculate_scale_pos_weight(target)

    smallest_class_size = int(
        target.value_counts().min()
    )

    if cv_folds > smallest_class_size:
        raise ValueError(
            "cv_folds cannot exceed the size of the smallest class."
        )

    cross_validation = StratifiedKFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=random_seed,
    )

    probabilities = np.full(
        shape=len(features),
        fill_value=np.nan,
        dtype=np.float64,
    )

    for (
        training_positions,
        validation_positions,
    ) in cross_validation.split(
        features,
        target,
    ):
        fold_features_train = features.iloc[
            training_positions
        ]

        fold_target_train = target.iloc[
            training_positions
        ]

        fold_features_validation = features.iloc[
            validation_positions
        ]

        scale_pos_weight = calculate_scale_pos_weight(
            fold_target_train
        )

        model = build_xgboost_pipeline(
            scale_pos_weight=scale_pos_weight,
            random_seed=random_seed,
        )

        model.fit(
            fold_features_train,
            fold_target_train,
        )

        probability_matrix = np.asarray(
            model.predict_proba(
                fold_features_validation
            ),
            dtype=np.float64,
        )

        if (
            probability_matrix.ndim != 2
            or probability_matrix.shape[1] < 2
        ):
            raise RuntimeError(
                "The classifier did not return binary probabilities."
            )

        probabilities[
            validation_positions
        ] = probability_matrix[:, 1]

    if not np.isfinite(probabilities).all():
        raise RuntimeError(
            "Not every training row received an out-of-fold probability."
        )

    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
    ):
        raise RuntimeError(
            "Generated probabilities must be between 0 and 1."
        )

    return pd.Series(
        probabilities,
        index=features.index,
        name="churn_probability",
    )