"""Tests for MLflow champion model tracking."""

from pathlib import Path

import mlflow
import pandas as pd
import pytest
from mlflow import MlflowClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from churn_prediction.tracking.champion import (
    log_champion_run,
)
from churn_prediction.tracking.mlflow_tracking import (
    configure_mlflow_experiment,
)


def build_sqlite_uri(
    database_path: Path,
) -> str:
    """Create a portable SQLite URI."""

    return (
        "sqlite:///"
        f"{database_path.resolve().as_posix()}"
    )


def build_test_model() -> tuple[
    Pipeline,
    pd.DataFrame,
]:
    """Train a small binary classifier for tracking tests."""

    features = pd.DataFrame(
        {
            "feature_one": [
                0.0,
                0.5,
                1.0,
                1.5,
                2.0,
                2.5,
            ],
            "feature_two": [
                0.0,
                1.0,
                0.0,
                1.0,
                0.0,
                1.0,
            ],
        }
    )

    target = pd.Series(
        [0, 0, 0, 1, 1, 1]
    )

    model = Pipeline(
        steps=[
            (
                "classifier",
                LogisticRegression(
                    random_state=42
                ),
            ),
        ]
    )

    model.fit(
        features,
        target,
    )

    return model, features


def test_log_champion_run_registers_model_and_alias(
    tmp_path: Path,
) -> None:
    """A champion run should create a registered model version."""

    original_tracking_uri = (
        mlflow.get_tracking_uri()
    )

    try:
        tracking_uri = build_sqlite_uri(
            tmp_path / "mlflow.db"
        )

        configure_mlflow_experiment(
            tracking_uri=tracking_uri,
            experiment_name="champion-test",
            artifact_dir=(
                tmp_path / "artifacts"
            ),
        )

        model, features = build_test_model()

        report_path = tmp_path / "report.json"

        report_path.write_text(
            '{"status": "passed"}',
            encoding="utf-8",
        )

        result = log_champion_run(
            model=model,
            input_example=features.head(2),
            technical_metrics={
                "accuracy": 0.80,
            },
            business_metrics={
                "net_value": 100.0,
            },
            parameters={
                "random_seed": 42,
            },
            tags={
                "model_role": "champion",
            },
            artifact_paths=[
                report_path,
            ],
            registered_model_name=(
                "test-churn-model"
            ),
        )

        client = MlflowClient(
            tracking_uri=tracking_uri
        )

        stored_run = client.get_run(
            result.run_id
        )

        alias_version = (
            client.get_model_version_by_alias(
                name="test-churn-model",
                alias="champion",
            )
        )

        assert stored_run.data.metrics[
            "technical_accuracy"
        ] == pytest.approx(
            0.80
        )

        assert stored_run.data.metrics[
            "business_net_value"
        ] == pytest.approx(
            100.0
        )

        assert stored_run.data.params[
            "random_seed"
        ] == "42"

        assert str(alias_version.version) == (
            result.registered_model_version
        )

        assert result.registered_model_name == (
            "test-churn-model"
        )

    finally:
        mlflow.set_tracking_uri(
            original_tracking_uri
        )


def test_log_champion_run_rejects_empty_input(
    tmp_path: Path,
) -> None:
    """Model logging requires a representative input example."""

    model, _features = build_test_model()

    report_path = tmp_path / "report.json"

    report_path.write_text(
        "{}",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="input_example cannot be empty",
    ):
        log_champion_run(
            model=model,
            input_example=pd.DataFrame(),
            technical_metrics={
                "accuracy": 0.80,
            },
            business_metrics={
                "net_value": 100.0,
            },
            parameters={
                "random_seed": 42,
            },
            tags={},
            artifact_paths=[
                report_path,
            ],
            registered_model_name=(
                "test-churn-model"
            ),
        )


def test_log_champion_run_rejects_missing_artifact(
    tmp_path: Path,
) -> None:
    """Expected experiment artifacts must exist."""

    model, features = build_test_model()

    with pytest.raises(
        FileNotFoundError,
        match="artifact does not exist",
    ):
        log_champion_run(
            model=model,
            input_example=features.head(2),
            technical_metrics={
                "accuracy": 0.80,
            },
            business_metrics={
                "net_value": 100.0,
            },
            parameters={
                "random_seed": 42,
            },
            tags={},
            artifact_paths=[
                tmp_path / "missing.json",
            ],
            registered_model_name=(
                "test-churn-model"
            ),
        )