"""Run a fair training-only comparison of churn model candidates."""

from argparse import ArgumentParser, Namespace
from pathlib import Path

import pandas as pd

from churn_prediction.data.loader import load_customer_data
from churn_prediction.feature_engineering.build import prepare_model_data
from churn_prediction.feature_engineering.split import split_model_data
from churn_prediction.modelling.compare import (
    compare_candidate_models,
)


def parse_arguments() -> Namespace:
    """Read command-line options supplied by the user."""

    parser = ArgumentParser(
        description=(
            "Compare Logistic Regression, Random Forest, "
            "and XGBoost using training-only cross-validation."
        )
    )

    parser.add_argument(
        "data_path",
        type=Path,
        help="Path to the IBM Telco Customer Churn CSV file.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "artifacts/reports/model_comparison.csv"
        ),
        help=(
            "Location where the comparison table "
            "will be saved."
        ),
    )

    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="Number of stratified cross-validation folds.",
    )

    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed used for reproducible results.",
    )

    return parser.parse_args()


def main() -> None:
    """Load data, reserve the test set, and compare candidates."""

    arguments = parse_arguments()

    customer_data = load_customer_data(
        arguments.data_path
    )

    features, target = prepare_model_data(
        customer_data
    )

    (
        features_train,
        _features_test,
        target_train,
        _target_test,
    ) = split_model_data(
        features=features,
        target=target,
        random_seed=arguments.random_seed,
    )

    comparison = compare_candidate_models(
        features=features_train,
        target=target_train,
        cv_folds=arguments.cv_folds,
        random_seed=arguments.random_seed,
    )

    arguments.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    comparison.to_csv(
        arguments.output,
        index=False,
    )

    pd.set_option(
        "display.max_columns",
        None,
    )
    pd.set_option(
        "display.width",
        220,
    )

    print(
        "\nTraining-only cross-validation comparison:\n"
    )
    print(
        comparison.round(4).to_string(
            index=False
        )
    )

    print(
        "\nTraining rows:",
        len(features_train),
    )
    print(
        "Training churn rate:",
        round(float(target_train.mean()), 4),
    )
    print(
        "Validation folds:",
        arguments.cv_folds,
    )
    print(
        "Saved results to:",
        arguments.output.resolve(),
    )
    print(
        "\nThe reserved test set was not used "
        "during model comparison."
    )


if __name__ == "__main__":
    main()