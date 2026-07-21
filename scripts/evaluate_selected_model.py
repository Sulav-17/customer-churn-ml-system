"""Train the selected XGBoost model and evaluate it once on the test set."""

from argparse import ArgumentParser, Namespace
from json import dumps
from pathlib import Path

from joblib import dump

from churn_prediction.data.loader import load_customer_data
from churn_prediction.feature_engineering.build import prepare_model_data
from churn_prediction.feature_engineering.split import split_model_data
from churn_prediction.modelling.compare import (
    calculate_scale_pos_weight,
)
from churn_prediction.modelling.evaluate import (
    evaluate_classifier,
)
from churn_prediction.modelling.train import (
    build_xgboost_pipeline,
)


def parse_arguments() -> Namespace:
    """Read command-line options supplied by the user."""

    parser = ArgumentParser(
        description=(
            "Train the selected XGBoost churn model and evaluate "
            "it once on the reserved test set."
        )
    )

    parser.add_argument(
        "data_path",
        type=Path,
        help="Path to the validated customer churn CSV file.",
    )

    parser.add_argument(
        "--metrics-output",
        type=Path,
        default=Path(
            "artifacts/reports/xgboost_test_metrics.json"
        ),
        help="Location where test metrics will be saved.",
    )

    parser.add_argument(
        "--model-output",
        type=Path,
        default=Path(
            "artifacts/models/xgboost_churn_pipeline.joblib"
        ),
        help="Location where the trained pipeline will be saved.",
    )

    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed used for reproducible training.",
    )

    return parser.parse_args()


def main() -> None:
    """Train XGBoost and evaluate it on the untouched test set."""

    arguments = parse_arguments()

    customer_data = load_customer_data(
        arguments.data_path
    )

    features, target = prepare_model_data(
        customer_data
    )

    (
        features_train,
        features_test,
        target_train,
        target_test,
    ) = split_model_data(
        features=features,
        target=target,
        random_seed=arguments.random_seed,
    )

    scale_pos_weight = calculate_scale_pos_weight(
        target_train
    )

    model = build_xgboost_pipeline(
        scale_pos_weight=scale_pos_weight,
        random_seed=arguments.random_seed,
    )

    model.fit(
        features_train,
        target_train,
    )

    metrics = evaluate_classifier(
        model=model,
        features=features_test,
        target=target_test,
        threshold=0.50,
    )

    arguments.metrics_output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    arguments.model_output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    arguments.metrics_output.write_text(
        dumps(
            metrics.to_dict(),
            indent=2,
        ),
        encoding="utf-8",
    )

    dump(
        model,
        arguments.model_output,
    )

    print(
        "\nSelected model: XGBoost"
    )
    print(
        "Training rows:",
        len(features_train),
    )
    print(
        "Testing rows:",
        len(features_test),
    )
    print(
        "Scale positive weight:",
        round(scale_pos_weight, 4),
    )
    print(
        "\nReserved test-set metrics:\n"
    )

    for metric_name, metric_value in metrics.to_dict().items():
        print(
            f"{metric_name}: {metric_value}"
        )

    print(
        "\nSaved metrics to:",
        arguments.metrics_output.resolve(),
    )
    print(
        "Saved trained pipeline to:",
        arguments.model_output.resolve(),
    )


if __name__ == "__main__":
    main()