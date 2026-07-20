from pathlib import Path

import pandas as pd
import pytest

from churn_prediction.analysis.report import (
    build_category_churn_table,
    generate_eda_artifacts,
)


@pytest.fixture
def sample_eda_data() -> pd.DataFrame:
    """Create predictable customer data for EDA tests."""

    return pd.DataFrame(
        {
            "customerID": ["C001", "C002", "C003", "C004"],
            "tenure": [1, 5, 24, 48],
            "MonthlyCharges": [90.0, 80.0, 60.0, 40.0],
            "TotalCharges": [90.0, 400.0, 1440.0, 1920.0],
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
            "Churn": ["Yes", "No", "No", "No"],
        }
    )


def test_build_category_churn_table(
    sample_eda_data: pd.DataFrame,
) -> None:
    result = build_category_churn_table(
        sample_eda_data,
        "Contract",
    )

    month_to_month = result.loc[
        result["Contract"].eq("Month-to-month")
    ].iloc[0]

    assert month_to_month["customer_count"] == 2
    assert month_to_month["churn_count"] == 1
    assert month_to_month["churn_rate"] == pytest.approx(0.5)


def test_generate_eda_artifacts_creates_files(
    sample_eda_data: pd.DataFrame,
    tmp_path: Path,
) -> None:
    artifacts = generate_eda_artifacts(
        sample_eda_data,
        tmp_path,
    )

    assert len(artifacts) == 8

    for file_path in artifacts.values():
        assert file_path.exists()
        assert file_path.stat().st_size > 0