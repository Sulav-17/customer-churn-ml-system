from pathlib import Path

import pandas as pd
import pytest

from churn_prediction.data.loader import DataLoadError, load_customer_data

VALID_CUSTOMER: dict[str, object] = {
    "customerID": "0001-TEST",
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "No",
    "DeviceProtection": "Yes",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "One year",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 65.50,
    "TotalCharges": 786.00,
    "Churn": "No",
}


def write_customer_csv(
    file_path: Path,
    rows: list[dict[str, object]],
) -> None:
    """Write customer records to a temporary CSV file."""

    pd.DataFrame(rows).to_csv(file_path, index=False)


def test_load_customer_data_accepts_valid_data(
    tmp_path: Path,
) -> None:
    file_path = tmp_path / "customers.csv"
    write_customer_csv(file_path, [VALID_CUSTOMER])

    data = load_customer_data(file_path)

    assert data.shape == (1, 21)
    assert data.loc[0, "customerID"] == "0001-TEST"
    assert data.loc[0, "TotalCharges"] == 786.00


def test_load_customer_data_rejects_missing_file(
    tmp_path: Path,
) -> None:
    missing_file = tmp_path / "missing.csv"

    with pytest.raises(
        DataLoadError,
        match="does not exist",
    ):
        load_customer_data(missing_file)


def test_load_customer_data_rejects_missing_column(
    tmp_path: Path,
) -> None:
    customer = VALID_CUSTOMER.copy()
    customer.pop("Churn")

    file_path = tmp_path / "missing-column.csv"
    write_customer_csv(file_path, [customer])

    with pytest.raises(
        DataLoadError,
        match="missing required columns: Churn",
    ):
        load_customer_data(file_path)


def test_load_customer_data_rejects_duplicate_customer_ids(
    tmp_path: Path,
) -> None:
    duplicate_customer = VALID_CUSTOMER.copy()

    file_path = tmp_path / "duplicates.csv"
    write_customer_csv(
        file_path,
        [VALID_CUSTOMER, duplicate_customer],
    )

    with pytest.raises(
        DataLoadError,
        match="validation failed",
    ):
        load_customer_data(file_path)


def test_load_customer_data_rejects_invalid_category(
    tmp_path: Path,
) -> None:
    customer = VALID_CUSTOMER.copy()
    customer["Contract"] = "Five year"

    file_path = tmp_path / "invalid-category.csv"
    write_customer_csv(file_path, [customer])

    with pytest.raises(
        DataLoadError,
        match="validation failed",
    ):
        load_customer_data(file_path)


def test_blank_total_charges_becomes_zero_for_new_customer(
    tmp_path: Path,
) -> None:
    customer = VALID_CUSTOMER.copy()
    customer["tenure"] = 0
    customer["TotalCharges"] = ""

    file_path = tmp_path / "new-customer.csv"
    write_customer_csv(file_path, [customer])

    data = load_customer_data(file_path)

    assert data.loc[0, "TotalCharges"] == 0.0


def test_missing_total_charges_rejected_for_existing_customer(
    tmp_path: Path,
) -> None:
    customer = VALID_CUSTOMER.copy()
    customer["tenure"] = 12
    customer["TotalCharges"] = ""

    file_path = tmp_path / "missing-charges.csv"
    write_customer_csv(file_path, [customer])

    with pytest.raises(
        DataLoadError,
        match="missing for 1 existing customer",
    ):
        load_customer_data(file_path)