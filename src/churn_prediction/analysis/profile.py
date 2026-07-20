from typing import Any

import pandas as pd


def calculate_churn_rate(data: pd.DataFrame) -> float:
    """Return the percentage of customers who churned."""

    churned = data["Churn"].eq("Yes")
    return float(churned.mean())


def find_duplicate_customer_count(data: pd.DataFrame) -> int:
    """Count duplicated customer identifiers."""

    return int(data["customerID"].duplicated().sum())


def find_missing_values(data: pd.DataFrame) -> dict[str, int]:
    """Return columns that contain missing values."""

    missing_counts = data.isna().sum()
    missing_counts = missing_counts[missing_counts > 0]

    return {
        str(column): int(count)
        for column, count in missing_counts.items()
    }


def summarize_numeric_columns(
    data: pd.DataFrame,
) -> dict[str, dict[str, float]]:
    """Summarize the main numeric customer fields."""

    numeric_columns = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
    ]

    summary: dict[str, dict[str, float]] = {}

    for column in numeric_columns:
        values = data[column]

        summary[column] = {
            "minimum": float(values.min()),
            "maximum": float(values.max()),
            "mean": float(values.mean()),
            "median": float(values.median()),
        }

    return summary


def calculate_category_churn_rates(
    data: pd.DataFrame,
    column: str,
) -> dict[str, float]:
    """Calculate churn rate for each category in a column."""

    churn_indicator = data["Churn"].eq("Yes")

    grouped_rates = (
        data.assign(churned=churn_indicator)
        .groupby(column, dropna=False)["churned"]
        .mean()
        .sort_values(ascending=False)
    )

    return {
        str(category): float(rate)
        for category, rate in grouped_rates.items()
    }


def build_dataset_profile(
    data: pd.DataFrame,
) -> dict[str, Any]:
    """Build a reusable high-level profile of the churn dataset."""

    return {
        "row_count": int(len(data)),
        "column_count": int(len(data.columns)),
        "churn_count": int(data["Churn"].eq("Yes").sum()),
        "non_churn_count": int(data["Churn"].eq("No").sum()),
        "churn_rate": calculate_churn_rate(data),
        "duplicate_customer_count": find_duplicate_customer_count(data),
        "missing_values": find_missing_values(data),
        "numeric_summary": summarize_numeric_columns(data),
        "contract_churn_rates": calculate_category_churn_rates(
            data,
            "Contract",
        ),
        "internet_service_churn_rates": calculate_category_churn_rates(
            data,
            "InternetService",
        ),
        "payment_method_churn_rates": calculate_category_churn_rates(
            data,
            "PaymentMethod",
        ),
    }