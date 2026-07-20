import pandas as pd
import pytest

from churn_prediction.analysis.profile import (
    build_dataset_profile,
    calculate_category_churn_rates,
    calculate_churn_rate,
    find_missing_values,
    summarize_numeric_columns,
)


@pytest.fixture
def sample_customer_data() -> pd.DataFrame:
    """Create a small predictable dataset for profiling tests."""

    return pd.DataFrame(
        {
            "customerID": ["C001", "C002", "C003", "C004"],
            "tenure": [1, 12, 24, 48],
            "MonthlyCharges": [80.0, 70.0, 60.0, 50.0],
            "TotalCharges": [80.0, 840.0, 1440.0, 2400.0],
            "Contract": [
                "Month-to-month",
                "Month-to-month",
                "One year",
                "Two year",
            ],
            "InternetService": [
                "Fiber optic",
                "Fiber optic",
                "DSL",
                "No",
            ],
            "PaymentMethod": [
                "Electronic check",
                "Mailed check",
                "Credit card (automatic)",
                "Bank transfer (automatic)",
            ],
            "Churn": ["Yes", "Yes", "No", "No"],
        }
    )


def test_calculate_churn_rate(
    sample_customer_data: pd.DataFrame,
) -> None:
    churn_rate = calculate_churn_rate(sample_customer_data)

    assert churn_rate == pytest.approx(0.5)


def test_find_missing_values_returns_only_missing_columns() -> None:
    data = pd.DataFrame(
        {
            "complete": [1, 2],
            "incomplete": [1, None],
        }
    )

    result = find_missing_values(data)

    assert result == {"incomplete": 1}


def test_summarize_numeric_columns(
    sample_customer_data: pd.DataFrame,
) -> None:
    summary = summarize_numeric_columns(sample_customer_data)

    assert summary["tenure"]["minimum"] == 1.0
    assert summary["tenure"]["maximum"] == 48.0
    assert summary["MonthlyCharges"]["mean"] == 65.0
    assert summary["TotalCharges"]["median"] == 1140.0


def test_calculate_category_churn_rates(
    sample_customer_data: pd.DataFrame,
) -> None:
    result = calculate_category_churn_rates(
        sample_customer_data,
        "Contract",
    )

    assert result["Month-to-month"] == pytest.approx(1.0)
    assert result["One year"] == pytest.approx(0.0)
    assert result["Two year"] == pytest.approx(0.0)


def test_build_dataset_profile(
    sample_customer_data: pd.DataFrame,
) -> None:
    profile = build_dataset_profile(sample_customer_data)

    assert profile["row_count"] == 4
    assert profile["column_count"] == 8
    assert profile["churn_count"] == 2
    assert profile["non_churn_count"] == 2
    assert profile["churn_rate"] == pytest.approx(0.5)
    assert profile["duplicate_customer_count"] == 0