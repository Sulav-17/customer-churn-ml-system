from pathlib import Path

import pandas as pd
from pandera.errors import SchemaErrors

from churn_prediction.data.schema import (
    CUSTOMER_DATA_SCHEMA,
    REQUIRED_COLUMNS,
)


class DataLoadError(ValueError):
    """Raised when customer data cannot be loaded or validated."""


def _normalize_customer_data(data: pd.DataFrame) -> pd.DataFrame:
    """Clean basic formatting differences before schema validation."""

    cleaned = data.copy()

    text_columns = cleaned.select_dtypes(
        include=["object", "string"]
    ).columns

    for column in text_columns:
        cleaned[column] = cleaned[column].astype("string").str.strip()

    raw_total_charges = cleaned["TotalCharges"]

    blank_total_charges = (
        raw_total_charges.isna()
        | raw_total_charges.astype("string").str.strip().eq("")
    )

    cleaned["TotalCharges"] = pd.to_numeric(
        raw_total_charges,
        errors="coerce",
    )

    invalid_total_charges = (
        cleaned["TotalCharges"].isna()
        & ~blank_total_charges
    )

    if invalid_total_charges.any():
        invalid_count = int(invalid_total_charges.sum())
        raise DataLoadError(
            f"TotalCharges contains {invalid_count} invalid value(s)."
        )

    numeric_tenure = pd.to_numeric(
        cleaned["tenure"],
        errors="coerce",
    )

    new_customer_rows = (
        cleaned["TotalCharges"].isna()
        & numeric_tenure.eq(0)
    )

    cleaned.loc[new_customer_rows, "TotalCharges"] = 0.0

    remaining_missing = cleaned["TotalCharges"].isna()

    if remaining_missing.any():
        missing_count = int(remaining_missing.sum())
        raise DataLoadError(
            f"TotalCharges is missing for {missing_count} existing customer(s)."
        )

    return cleaned


def load_customer_data(file_path: str | Path) -> pd.DataFrame:
    """Load, normalize, and validate a customer churn CSV file."""

    path = Path(file_path)

    if not path.exists():
        raise DataLoadError(f"Customer data file does not exist: {path}")

    if not path.is_file():
        raise DataLoadError(f"Customer data path is not a file: {path}")

    try:
        data = pd.read_csv(
            path,
            keep_default_na=False,
        )
    except (OSError, pd.errors.ParserError) as error:
        raise DataLoadError(
            f"Customer data could not be read: {path}"
        ) from error

    missing_columns = REQUIRED_COLUMNS.difference(data.columns)

    if missing_columns:
        formatted_columns = ", ".join(sorted(missing_columns))
        raise DataLoadError(
            f"Customer data is missing required columns: {formatted_columns}"
        )

    normalized_data = _normalize_customer_data(data)

    try:
        validated_data = CUSTOMER_DATA_SCHEMA.validate(
            normalized_data,
            lazy=True,
        )
    except SchemaErrors as error:
        raise DataLoadError(
            f"Customer data validation failed:\n{error.failure_cases}"
        ) from error

    return validated_data.reset_index(drop=True)