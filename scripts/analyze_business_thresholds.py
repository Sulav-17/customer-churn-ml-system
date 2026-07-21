"""Select a churn threshold using training-only business evaluation."""

from argparse import ArgumentParser, Namespace
from json import dumps, loads
from pathlib import Path

import numpy as np

from churn_prediction.business.economics import (
    CampaignAssumptions,
    build_threshold_business_table,
    select_business_threshold,
)
from churn_prediction.data.loader import load_customer_data
from churn_prediction.feature_engineering.build import (
    prepare_model_data,
)
from churn_prediction.feature_engineering.split import (
    split_model_data,
)
from churn_prediction.modelling.validation import (
    generate_xgboost_oof_probabilities,
)


def parse_arguments() -> Namespace:
    """Read command-line business assumptions."""

    parser = ArgumentParser(
        description=(
            "Select a retention campaign threshold using "
            "out-of-fold training predictions."
        )
    )

    parser.add_argument(
        "data_path",
        type=Path,
        help="Path to the validated customer churn CSV file.",
    )

    parser.add_argument(
        "--table-output",
        type=Path,
        default=Path(
            "artifacts/reports/"
            "business_threshold_analysis.csv"
        ),
        help="Location for the complete threshold table.",
    )

    parser.add_argument(
        "--selection-output",
        type=Path,
        default=Path(
            "artifacts/reports/"
            "selected_business_threshold.json"
        ),
        help="Location for the selected threshold summary.",
    )

    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="Number of out-of-fold validation folds.",
    )

    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed for reproducible validation.",
    )

    parser.add_argument(
        "--value-horizon-months",
        type=int,
        default=12,
        help="Number of future revenue months considered.",
    )

    parser.add_argument(
        "--retention-success-rate",
        type=float,
        default=0.25,
        help="Expected fraction of targeted churners retained.",
    )

    parser.add_argument(
        "--contact-cost",
        type=float,
        default=5.0,
        help="Expected contact cost per targeted customer.",
    )

    parser.add_argument(
        "--incentive-cost",
        type=float,
        default=40.0,
        help="Expected incentive cost per targeted customer.",
    )

    parser.add_argument(
        "--gross-margin-rate",
        type=float,
        default=0.70,
        help="Gross margin applied to retained revenue.",
    )

    parser.add_argument(
        "--minimum-recall",
        type=float,
        default=0.0,
        help="Minimum acceptable churn recall.",
    )

    parser.add_argument(
        "--maximum-target-rate",
        type=float,
        default=1.0,
        help="Maximum fraction of customers the campaign can target.",
    )

    return parser.parse_args()


def main() -> None:
    """Generate training-only campaign economics and select a threshold."""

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

    probabilities = generate_xgboost_oof_probabilities(
        features=features_train,
        target=target_train,
        cv_folds=arguments.cv_folds,
        random_seed=arguments.random_seed,
    )

    assumptions = CampaignAssumptions(
        value_horizon_months=(
            arguments.value_horizon_months
        ),
        retention_success_rate=(
            arguments.retention_success_rate
        ),
        contact_cost_per_target=(
            arguments.contact_cost
        ),
        expected_incentive_cost_per_target=(
            arguments.incentive_cost
        ),
        gross_margin_rate=(
            arguments.gross_margin_rate
        ),
    )

    thresholds = np.arange(
        0.10,
        0.91,
        0.05,
    )

    threshold_table = build_threshold_business_table(
        probabilities=probabilities,
        target=target_train,
        monthly_charges=features_train[
            "MonthlyCharges"
        ],
        assumptions=assumptions,
        thresholds=thresholds,
    )

    selected = select_business_threshold(
        results=threshold_table,
        minimum_recall=arguments.minimum_recall,
        maximum_target_rate=(
            arguments.maximum_target_rate
        ),
    )

    arguments.table_output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    arguments.selection_output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    threshold_table.to_csv(
        arguments.table_output,
        index=False,
    )

    selected_metrics = loads(
        selected.to_json()
    )

    selection_payload = {
        "selection_basis": (
            "Highest expected net value using "
            "out-of-fold training predictions"
        ),
        "business_constraints": {
            "minimum_recall": arguments.minimum_recall,
            "maximum_target_rate": (
                arguments.maximum_target_rate
            ),
        },
        "assumptions": {
            "value_horizon_months": (
                assumptions.value_horizon_months
            ),
            "retention_success_rate": (
                assumptions.retention_success_rate
            ),
            "contact_cost_per_target": (
                assumptions.contact_cost_per_target
            ),
            "expected_incentive_cost_per_target": (
                assumptions
                .expected_incentive_cost_per_target
            ),
            "total_cost_per_target": (
                assumptions.cost_per_target
            ),
            "gross_margin_rate": (
                assumptions.gross_margin_rate
            ),
        },
        "selected_metrics": selected_metrics,
    }

    arguments.selection_output.write_text(
        dumps(
            selection_payload,
            indent=2,
        ),
        encoding="utf-8",
    )

    display_columns = [
        "threshold",
        "targeted_customers",
        "target_rate",
        "precision",
        "recall",
        "revenue_at_risk_capture_rate",
        "campaign_cost",
        "expected_retained_value",
        "net_value",
        "roi",
    ]

    print(
        "\nTraining-only threshold analysis:\n"
    )

    print(
        threshold_table[
            display_columns
        ].round(4).to_string(
            index=False
        )
    )

    print(
        "\nSelected business threshold:\n"
    )

    print(
        selected[
            display_columns
        ].round(4).to_string()
    )

    print(
        "\nTraining customers:",
        len(features_train),
    )

    print(
        "Out-of-fold validation folds:",
        arguments.cv_folds,
    )

    print(
        "Saved threshold table to:",
        arguments.table_output.resolve(),
    )

    print(
        "Saved selected threshold to:",
        arguments.selection_output.resolve(),
    )

    print(
        "\nThe reserved test set was not used "
        "to select the business threshold."
    )


if __name__ == "__main__":
    main()