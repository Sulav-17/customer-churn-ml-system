import numpy as np
import pandas as pd
import pytest

from churn_prediction.feature_engineering.build import (
    engineer_customer_features,
    prepare_model_data,
)
from churn_prediction.feature_engineering.preprocessor import (
    build_preprocessor,
)
from churn_prediction.feature_engineering.split import split_model_data


@pytest.fixture
def sample_feature_data() -> pd.DataFrame:
    """Create predictable customer records for feature tests."""

    rows: list[dict[str, object]] = []

    for index in range(8):
        churned = index % 2 == 0

        rows.append(
            {
                "customerID": f"C{index:03d}",
                "gender": "Female" if churned else "Male",
                "SeniorCitizen": int(index >= 6),
                "Partner": "No" if churned else "Yes",
                "Dependents": "No",
                "tenure": index + 1,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": (
                    "Fiber optic" if churned else "DSL"
                ),
                "OnlineSecurity": "No" if churned else "Yes",
                "OnlineBackup": "No",
                "DeviceProtection": "Yes",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "No",
                "Contract": (
                    "Month-to-month"
                    if churned
                    else "One year"
                ),
                "PaperlessBilling": "Yes",
                "PaymentMethod": (
                    "Electronic check"
                    if churned
                    else "Credit card (automatic)"
                ),
                "MonthlyCharges": 50.0 + index,
                "TotalCharges": (50.0 + index) * (index + 1),
                "Churn": "Yes" if churned else "No",
            }
        )

    return pd.DataFrame(rows)


def test_engineer_customer_features(
    sample_feature_data: pd.DataFrame,
) -> None:
    result = engineer_customer_features(sample_feature_data)

    assert result.loc[0, "service_count"] == 2
    assert result.loc[0, "is_new_customer"] == 1
    assert result.loc[0, "has_long_term_contract"] == 0
    assert result.loc[1, "has_long_term_contract"] == 1
    assert result.loc[1, "uses_auto_payment"] == 1


def test_prepare_model_data_excludes_identifiers_and_target(
    sample_feature_data: pd.DataFrame,
) -> None:
    features, target = prepare_model_data(sample_feature_data)

    assert "customerID" not in features.columns
    assert "Churn" not in features.columns
    assert target.tolist() == [1, 0, 1, 0, 1, 0, 1, 0]


def test_split_model_data_preserves_classes(
    sample_feature_data: pd.DataFrame,
) -> None:
    features, target = prepare_model_data(sample_feature_data)

    features_train, features_test, target_train, target_test = (
        split_model_data(
            features,
            target,
            test_size=0.25,
        )
    )

    assert len(features_train) == 6
    assert len(features_test) == 2
    assert target_train.sum() == 3
    assert target_test.sum() == 1


def test_preprocessor_creates_numeric_model_data(
    sample_feature_data: pd.DataFrame,
) -> None:
    features, _ = prepare_model_data(sample_feature_data)
    preprocessor = build_preprocessor()

    transformed = preprocessor.fit_transform(features)

    assert transformed.shape[0] == 8
    assert transformed.shape[1] > features.shape[1]
    assert np.isfinite(transformed).all()


def test_split_rejects_invalid_test_size(
    sample_feature_data: pd.DataFrame,
) -> None:
    features, target = prepare_model_data(sample_feature_data)

    with pytest.raises(
        ValueError,
        match="between 0 and 1",
    ):
        split_model_data(
            features,
            target,
            test_size=1.5,
        )