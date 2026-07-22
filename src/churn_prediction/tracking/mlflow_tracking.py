"""MLflow experiment configuration and initialization."""

from dataclasses import dataclass
from pathlib import Path

import mlflow
from mlflow import MlflowClient


@dataclass(frozen=True)
class MlflowExperiment:
    """Describe a configured MLflow experiment."""

    experiment_id: str
    experiment_name: str
    tracking_uri: str
    artifact_location: str


def configure_mlflow_experiment(
    tracking_uri: str,
    experiment_name: str,
    artifact_dir: Path,
) -> MlflowExperiment:
    """Configure MLflow and create the experiment when needed."""

    normalized_tracking_uri = tracking_uri.strip()
    normalized_experiment_name = experiment_name.strip()

    if not normalized_tracking_uri:
        raise ValueError(
            "tracking_uri cannot be empty."
        )

    if not normalized_experiment_name:
        raise ValueError(
            "experiment_name cannot be empty."
        )

    resolved_artifact_dir = artifact_dir.resolve()

    resolved_artifact_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    artifact_location = (
        resolved_artifact_dir.as_uri()
    )

    mlflow.set_tracking_uri(
        normalized_tracking_uri
    )

    client = MlflowClient(
        tracking_uri=normalized_tracking_uri
    )

    experiment = client.get_experiment_by_name(
        normalized_experiment_name
    )

    if experiment is None:
        experiment_id = client.create_experiment(
            name=normalized_experiment_name,
            artifact_location=artifact_location,
        )

        experiment = client.get_experiment(
            experiment_id
        )

    mlflow.set_experiment(
        normalized_experiment_name
    )

    return MlflowExperiment(
        experiment_id=experiment.experiment_id,
        experiment_name=experiment.name,
        tracking_uri=normalized_tracking_uri,
        artifact_location=(
            experiment.artifact_location
        ),
    )