import pandas as pd

RAW_NUMERIC_COLUMNS = (
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
)

CATEGORICAL_COLUMNS = (
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
)

SERVICE_COLUMNS = (
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)

ENGINEERED_NUMERIC_COLUMNS = (
    "service_count",
    "is_new_customer",
    "has_long_term_contract",
    "uses_auto_payment",
)

MODEL_FEATURE_COLUMNS = (
    *RAW_NUMERIC_COLUMNS,
    *CATEGORICAL_COLUMNS,
    *ENGINEERED_NUMERIC_COLUMNS,
)


def engineer_customer_features(
    data: pd.DataFrame,
) -> pd.DataFrame:
    """Create useful business features from raw customer data."""

    required_columns = {
        "tenure",
        "Contract",
        "PaymentMethod",
        *SERVICE_COLUMNS,
    }

    missing_columns = required_columns.difference(data.columns)

    if missing_columns:
        formatted_columns = ", ".join(sorted(missing_columns))
        raise ValueError(
            f"Feature engineering is missing columns: {formatted_columns}"
        )

    engineered = data.copy()

    service_indicators = [
        engineered[column].eq("Yes").astype(int)
        for column in SERVICE_COLUMNS
    ]

    engineered["service_count"] = sum(service_indicators)

    engineered["is_new_customer"] = (
        engineered["tenure"]
        .le(6)
        .astype(int)
    )

    engineered["has_long_term_contract"] = (
        engineered["Contract"]
        .isin(["One year", "Two year"])
        .astype(int)
    )

    engineered["uses_auto_payment"] = (
        engineered["PaymentMethod"]
        .isin(
            [
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ]
        )
        .astype(int)
    )

    return engineered


def prepare_model_data(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate model inputs from the churn target."""

    if "Churn" not in data.columns:
        raise ValueError("Customer data does not contain the Churn target.")

    engineered = engineer_customer_features(data)

    features = engineered.loc[
        :,
        list(MODEL_FEATURE_COLUMNS),
    ].copy()

    target = engineered["Churn"].map(
        {
            "No": 0,
            "Yes": 1,
        }
    )

    if target.isna().any():
        raise ValueError(
            "Churn must contain only Yes or No values."
        )

    return features, target.astype(int)