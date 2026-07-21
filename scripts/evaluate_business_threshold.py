"""Evaluate the selected business threshold on the reserved test set."""

from argparse import ArgumentParser, Namespace
from json import dumps, loads
from pathlib import Path
from typing import Any

from churn_prediction.business.economics import (
    CampaignAssumptions,
    evaluate_campaign_threshold,
)
from churn_prediction.data.loader import load_customer_data
from churn_prediction.feature_engineering.build import (
    prepare_model_data,
)
from churn_prediction.feature_engineering.split import (
    split_model_data,
)
from churn_prediction.modelling.compare import (
    calculate_scale_pos_weight,
)
from churn_prediction.modelling.train import (
    build_xgboost_pipeline,
)


def parse_arguments() -> Namespace:
    """Read command-line options."""

    parser = ArgumentParser(
        description=(
            "Evaluate the training-selected business threshold "
            "once on the reserved test set."
        )
    )

    parser.add_argument(
        "data_path",
        type=Path,
        help="Path to the validated customer churn CSV file.",
    )

    parser.add_argument(
        "--selection-path",
        type=Path,
        default=Path(
            "artifacts/reports/"
            "selected_business_threshold.json"
        ),
        help=(
            "Path to the training-selected threshold "
            "and campaign assumptions."
        ),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "artifacts/reports/"
            "business_test_evaluation.json"
        ),
        help="Location for the final business evaluation.",
    )

    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed used for reproducible training.",
    )

    return parser.parse_args()


def load_selection_payload(
    selection_path: Path,
) -> dict[str, Any]:
    """Load and validate the saved threshold selection."""

    if not selection_path.exists():
        raise FileNotFoundError(
            f"Selection file does not exist: {selection_path}"
        )

    payload = loads(
        selection_path.read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(payload, dict):
        raise ValueError(
            "Selection payload must be a JSON object."
        )

    required_sections = {
        "assumptions",
        "selected_metrics",
    }

    missing_sections = required_sections.difference(
        payload
    )

    if missing_sections:
        missing_text = ", ".join(
            sorted(missing_sections)
        )

        raise ValueError(
            f"Selection payload is missing: {missing_text}"
        )

    return payload


def main() -> None:
    """Evaluate the fixed threshold on unseen test customers."""

    arguments = parse_arguments()

    selection_payload = load_selection_payload(
        arguments.selection_path
    )

    assumption_values = selection_payload[
        "assumptions"
    ]

    selected_values = selection_payload[
        "selected_metrics"
    ]

    threshold = float(
        selected_values["threshold"]
    )

    assumptions = CampaignAssumptions(
        value_horizon_months=int(
            assumption_values[
                "value_horizon_months"
            ]
        ),
        retention_success_rate=float(
            assumption_values[
                "retention_success_rate"
            ]
        ),
        contact_cost_per_target=float(
            assumption_values[
                "contact_cost_per_target"
            ]
        ),
        expected_incentive_cost_per_target=float(
            assumption_values[
                "expected_incentive_cost_per_target"
            ]
        ),
        gross_margin_rate=float(
            assumption_values[
                "gross_margin_rate"
            ]
        ),
    )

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

    probabilities = model.predict_proba(
        features_test
    )[:, 1]

    metrics = evaluate_campaign_threshold(
        probabilities=probabilities,
        target=target_test,
        monthly_charges=features_test[
            "MonthlyCharges"
        ],
        threshold=threshold,
        assumptions=assumptions,
    )

    output_payload = {
        "evaluation_basis": (
            "Training-selected threshold evaluated once "
            "on the reserved test set"
        ),
        "selected_threshold": threshold,
        "test_customers": len(features_test),
        "assumptions": assumption_values,
        "business_metrics": metrics.to_dict(),
    }

    arguments.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    arguments.output.write_text(
        dumps(
            output_payload,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "\nFinal reserved test-set business evaluation:\n"
    )

    for metric_name, metric_value in (
        metrics.to_dict().items()
    ):
        print(
            f"{metric_name}: {metric_value}"
        )

    print(
        "\nSelected threshold:",
        threshold,
    )

    print(
        "Test customers:",
        len(features_test),
    )

    print(
        "Saved final evaluation to:",
        arguments.output.resolve(),
    )

    print(
        "\nThe threshold and assumptions were loaded "
        "from the training-only selection."
    )


if __name__ == "__main__":
    main()