import pandas as pd
from sklearn.model_selection import train_test_split


def split_model_data(
    features: pd.DataFrame,
    target: pd.Series,
    test_size: float = 0.20,
    random_seed: int = 42,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.Series,
]:
    """Split model data while preserving the churn rate."""

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    if len(features) != len(target):
        raise ValueError(
            "Features and target must contain the same number of rows."
        )

    features_train, features_test, target_train, target_test = (
        train_test_split(
            features,
            target,
            test_size=test_size,
            random_state=random_seed,
            stratify=target,
        )
    )

    return (
        features_train,
        features_test,
        target_train,
        target_test,
    )