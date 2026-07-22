"""Tests for local MLflow experiment configuration."""

from pathlib import Path

import pytest
from mlflow import MlflowClient

from churn_prediction.tracking.mlflow_tracking import (
    configure_mlflow_experiment,
)


def build_sqlite_uri(
    database_path: Path,
) -> str:
    """Create a portable SQLite URI for a temporary database."""

    return (
        "sqlite:///"
        f"{database_path.resolve().as_posix()}"
    )


def test_configure_mlflow_creates_experiment(
    tmp_path: Path,
) -> None:
    """A missing MLflow experiment should be created."""

    database_path = tmp_path / "mlflow.db"
    artifact_dir = tmp_path / "artifacts"

    tracking_uri = build_sqlite_uri(
        database_path
    )

    result = configure_mlflow_experiment(
        tracking_uri=tracking_uri,
        experiment_name="test-churn-experiment",
        artifact_dir=artifact_dir,
    )

    client = MlflowClient(
        tracking_uri=tracking_uri
    )

    stored_experiment = (
        client.get_experiment_by_name(
            "test-churn-experiment"
        )
    )

    assert stored_experiment is not None
    assert result.experiment_id == (
        stored_experiment.experiment_id
    )

    assert result.experiment_name == (
        "test-churn-experiment"
    )

    assert artifact_dir.exists()


def test_configure_mlflow_reuses_existing_experiment(
    tmp_path: Path,
) -> None:
    """Repeated setup should reuse the existing experiment."""

    tracking_uri = build_sqlite_uri(
        tmp_path / "mlflow.db"
    )

    artifact_dir = tmp_path / "artifacts"

    first_result = configure_mlflow_experiment(
        tracking_uri=tracking_uri,
        experiment_name="repeatable-experiment",
        artifact_dir=artifact_dir,
    )

    second_result = configure_mlflow_experiment(
        tracking_uri=tracking_uri,
        experiment_name="repeatable-experiment",
        artifact_dir=artifact_dir,
    )

    assert second_result.experiment_id == (
        first_result.experiment_id
    )


@pytest.mark.parametrize(
    ("tracking_uri", "experiment_name", "error_message"),
    [
        (
            "",
            "valid-experiment",
            "tracking_uri cannot be empty",
        ),
        (
            "sqlite:///mlflow.db",
            "",
            "experiment_name cannot be empty",
        ),
    ],
)
def test_configure_mlflow_rejects_empty_settings(
    tmp_path: Path,
    tracking_uri: str,
    experiment_name: str,
    error_message: str,
) -> None:
    """Blank tracking settings should be rejected."""

    with pytest.raises(
        ValueError,
        match=error_message,
    ):
        configure_mlflow_experiment(
            tracking_uri=tracking_uri,
            experiment_name=experiment_name,
            artifact_dir=tmp_path / "artifacts",
        )