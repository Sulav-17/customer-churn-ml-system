from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn_prediction.feature_engineering.build import (
    CATEGORICAL_COLUMNS,
    ENGINEERED_NUMERIC_COLUMNS,
    RAW_NUMERIC_COLUMNS,
)

NUMERIC_COLUMNS = (
    *RAW_NUMERIC_COLUMNS,
    *ENGINEERED_NUMERIC_COLUMNS,
)


def build_preprocessor() -> ColumnTransformer:
    """Build the reusable numerical and categorical preprocessing pipeline."""

    numeric_pipeline = Pipeline(
        steps=[
            (
                "fill_missing",
                SimpleImputer(strategy="median"),
            ),
            (
                "scale",
                StandardScaler(),
            ),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "fill_missing",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "encode",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                list(NUMERIC_COLUMNS),
            ),
            (
                "categorical",
                categorical_pipeline,
                list(CATEGORICAL_COLUMNS),
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )