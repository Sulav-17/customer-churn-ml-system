"""Train, evaluate, log, and register the XGBoost champion model."""

from argparse import ArgumentParser, Namespace
from json import loads
from pathlib import Path
from typing import Any

from churn_prediction.business.economics import (
    CampaignAssumptions,
    evaluate_campaign_threshold,
)
from churn_prediction.core.config import (
    get_settings,
)
from churn_prediction.data.loader import (
    load_customer_data,
)
from churn_prediction.feature_engineering.build import (
    prepare_model_data,
)
from churn_prediction.feature_engineering.split import (
    split_model_data,
)
from churn_prediction.modelling.compare import (
    calculate_scale_pos_weight,
)
from churn_prediction.modelling.evaluate import (
    evaluate_classifier,
)
from churn_prediction.modelling.train import (
    build_xgboost_pipeline,
)
from churn_prediction.tracking.champion import (
    log_champion_run,
)
from churn_prediction.tracking.mlflow_tracking import (
    configure_mlflow_experiment,
)


def parse_arguments() -> Namespace:
    """Read command-line options."""

    parser = ArgumentParser(
        description=(
            "Log and register the selected XGBoost "
            "customer churn champion."
        )
    )

    parser.add_argument(
        "data_path",
        type=Path,
        help="Path to the validated churn CSV file.",
    )

    parser.add_argument(
        "--selection-path",
        type=Path,
        default=Path(
            "artifacts/reports/"
            "selected_business_threshold.json"
        ),
        help=(
            "Path to the selected threshold "
            "and campaign assumptions."
        ),
    )

    parser.add_argument(
        "--run-name",
        default="xgboost-champion",
        help="MLflow run display name.",
    )

    parser.add_argument(
        "--alias",
        default="champion",
        help="Registered model alias.",
    )

    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed used for training.",
    )

    return parser.parse_args()


def load_business_selection(
    selection_path: Path,
) -> tuple[
    float,
    CampaignAssumptions,
    dict[str, Any],
]:
    """Load the training-selected threshold and assumptions."""

    if not selection_path.is_file():
        raise FileNotFoundError(
            f"Selection file does not exist: "
            f"{selection_path}"
        )

    payload = loads(
        selection_path.read_text(
            encoding="utf-8"
        )
    )

    assumption_values = payload[
        "assumptions"
    ]

    threshold = float(
        payload["selected_metrics"]["threshold"]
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

    return (
        threshold,
        assumptions,
        assumption_values,
    )


def main() -> None:
    """Create the complete MLflow champion run."""

    arguments = parse_arguments()
    settings = get_settings()

    configure_mlflow_experiment(
        tracking_uri=(
            settings.mlflow_tracking_uri
        ),
        experiment_name=(
            settings.mlflow_experiment_name
        ),
        artifact_dir=(
            settings.mlflow_artifact_dir
        ),
    )

    (
        selected_threshold,
        assumptions,
        assumption_values,
    ) = load_business_selection(
        arguments.selection_path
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

    technical_metrics = evaluate_classifier(
        model=model,
        features=features_test,
        target=target_test,
        threshold=selected_threshold,
    )

    probabilities = model.predict_proba(
        features_test
    )[:, 1]

    business_metrics = evaluate_campaign_threshold(
        probabilities=probabilities,
        target=target_test,
        monthly_charges=features_test[
            "MonthlyCharges"
        ],
        threshold=selected_threshold,
        assumptions=assumptions,
    )

    classifier_parameters = model.named_steps[
        "classifier"
    ].get_params()

    parameters = {
        "model_family": "xgboost",
        "random_seed": arguments.random_seed,
        "training_rows": len(features_train),
        "test_rows": len(features_test),
        "raw_feature_count": (
            features_train.shape[1]
        ),
        "scale_pos_weight": scale_pos_weight,
        "selected_threshold": (
            selected_threshold
        ),
        "xgb_n_estimators": (
            classifier_parameters[
                "n_estimators"
            ]
        ),
        "xgb_learning_rate": (
            classifier_parameters[
                "learning_rate"
            ]
        ),
        "xgb_max_depth": (
            classifier_parameters[
                "max_depth"
            ]
        ),
        "xgb_subsample": (
            classifier_parameters[
                "subsample"
            ]
        ),
        "xgb_colsample_bytree": (
            classifier_parameters[
                "colsample_bytree"
            ]
        ),
        "value_horizon_months": (
            assumption_values[
                "value_horizon_months"
            ]
        ),
        "retention_success_rate": (
            assumption_values[
                "retention_success_rate"
            ]
        ),
        "cost_per_target": (
            assumptions.cost_per_target
        ),
        "gross_margin_rate": (
            assumption_values[
                "gross_margin_rate"
            ]
        ),
    }

    tags = {
        "model_role": "champion",
        "model_family": "xgboost",
        "selection_method": (
            "training_oof_business_net_value"
        ),
        "evaluation_dataset": (
            "reserved_test_set"
        ),
        "project_milestone": "8",
    }

    report_paths = [
        settings.report_dir
        / "model_comparison.csv",
        settings.report_dir
        / "xgboost_test_metrics.json",
        settings.report_dir
        / "business_threshold_analysis.csv",
        settings.report_dir
        / "selected_business_threshold.json",
        settings.report_dir
        / "business_test_evaluation.json",
    ]

    result = log_champion_run(
        model=model,
        input_example=(
            features_train.head(5).copy()
        ),
        technical_metrics=(
            technical_metrics.to_dict()
        ),
        business_metrics=(
            business_metrics.to_dict()
        ),
        parameters=parameters,
        tags=tags,
        artifact_paths=report_paths,
        registered_model_name=(
            settings
            .mlflow_registered_model_name
        ),
        alias=arguments.alias,
        run_name=arguments.run_name,
    )

    print(
        "\nMLflow champion model logged:\n"
    )

    print(
        "Run ID:",
        result.run_id,
    )

    print(
        "Model URI:",
        result.model_uri,
    )

    print(
        "Registered model:",
        result.registered_model_name,
    )

    print(
        "Registered version:",
        result.registered_model_version,
    )

    print(
        "Alias:",
        result.alias,
    )

    print(
        "\nTechnical test PR-AUC:",
        round(
            technical_metrics.pr_auc,
            4,
        ),
    )

    print(
        "Business test net value:",
        round(
            business_metrics.net_value,
            2,
        ),
    )

    print(
        "Business test ROI:",
        round(
            business_metrics.roi,
            4,
        ),
    )


if __name__ == "__main__":
    main()