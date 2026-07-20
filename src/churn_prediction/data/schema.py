import pandera.pandas as pa

YES_NO = ["Yes", "No"]

MULTIPLE_LINES = [
    "Yes",
    "No",
    "No phone service",
]

INTERNET_SERVICES = [
    "DSL",
    "Fiber optic",
    "No",
]

INTERNET_FEATURES = [
    "Yes",
    "No",
    "No internet service",
]

CONTRACTS = [
    "Month-to-month",
    "One year",
    "Two year",
]

PAYMENT_METHODS = [
    "Electronic check",
    "Mailed check",
    "Bank transfer (automatic)",
    "Credit card (automatic)",
]


CUSTOMER_DATA_SCHEMA = pa.DataFrameSchema(
    columns={
        "customerID": pa.Column(
            str,
            checks=pa.Check.str_length(min_value=1),
            unique=True,
        ),
        "gender": pa.Column(
            str,
            checks=pa.Check.isin(["Female", "Male"]),
        ),
        "SeniorCitizen": pa.Column(
            int,
            checks=pa.Check.isin([0, 1]),
        ),
        "Partner": pa.Column(str, checks=pa.Check.isin(YES_NO)),
        "Dependents": pa.Column(str, checks=pa.Check.isin(YES_NO)),
        "tenure": pa.Column(int, checks=pa.Check.ge(0)),
        "PhoneService": pa.Column(str, checks=pa.Check.isin(YES_NO)),
        "MultipleLines": pa.Column(
            str,
            checks=pa.Check.isin(MULTIPLE_LINES),
        ),
        "InternetService": pa.Column(
            str,
            checks=pa.Check.isin(INTERNET_SERVICES),
        ),
        "OnlineSecurity": pa.Column(
            str,
            checks=pa.Check.isin(INTERNET_FEATURES),
        ),
        "OnlineBackup": pa.Column(
            str,
            checks=pa.Check.isin(INTERNET_FEATURES),
        ),
        "DeviceProtection": pa.Column(
            str,
            checks=pa.Check.isin(INTERNET_FEATURES),
        ),
        "TechSupport": pa.Column(
            str,
            checks=pa.Check.isin(INTERNET_FEATURES),
        ),
        "StreamingTV": pa.Column(
            str,
            checks=pa.Check.isin(INTERNET_FEATURES),
        ),
        "StreamingMovies": pa.Column(
            str,
            checks=pa.Check.isin(INTERNET_FEATURES),
        ),
        "Contract": pa.Column(
            str,
            checks=pa.Check.isin(CONTRACTS),
        ),
        "PaperlessBilling": pa.Column(
            str,
            checks=pa.Check.isin(YES_NO),
        ),
        "PaymentMethod": pa.Column(
            str,
            checks=pa.Check.isin(PAYMENT_METHODS),
        ),
        "MonthlyCharges": pa.Column(
            float,
            checks=pa.Check.ge(0),
        ),
        "TotalCharges": pa.Column(
            float,
            checks=pa.Check.ge(0),
        ),
        "Churn": pa.Column(
            str,
            checks=pa.Check.isin(YES_NO),
        ),
    },
    strict=True,
    coerce=True,
    unique_column_names=True,
)


REQUIRED_COLUMNS = frozenset(CUSTOMER_DATA_SCHEMA.columns)