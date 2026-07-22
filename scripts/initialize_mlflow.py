"""Initialize the local MLflow experiment and storage."""

from churn_prediction.core.config import (
    get_settings,
)
from churn_prediction.tracking.mlflow_tracking import (
    configure_mlflow_experiment,
)


def main() -> None:
    """Create or reuse the configured MLflow experiment."""

    settings = get_settings()

    experiment = configure_mlflow_experiment(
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

    print(
        "\nMLflow experiment initialized:\n"
    )

    print(
        "Experiment ID:",
        experiment.experiment_id,
    )

    print(
        "Experiment name:",
        experiment.experiment_name,
    )

    print(
        "Tracking URI:",
        experiment.tracking_uri,
    )

    print(
        "Artifact location:",
        experiment.artifact_location,
    )


if __name__ == "__main__":
    main()