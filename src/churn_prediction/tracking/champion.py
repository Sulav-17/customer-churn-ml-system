"""Log and register the production champion model with MLflow."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature

ParameterValue = str | int | float | bool
MetricValue = int | float


@dataclass(frozen=True)
class ChampionRunResult:
    """Store identifiers created by a champion MLflow run."""

    run_id: str
    model_uri: str
    registered_model_name: str
    registered_model_version: str
    alias: str


def log_champion_run(
    model: Any,
    input_example: pd.DataFrame,
    technical_metrics: Mapping[str, MetricValue],
    business_metrics: Mapping[str, MetricValue],
    parameters: Mapping[str, ParameterValue],
    tags: Mapping[str, str],
    artifact_paths: Sequence[Path],
    registered_model_name: str,
    alias: str = "champion",
    run_name: str = "xgboost-champion",
) -> ChampionRunResult:
    """Log, register, and alias the selected champion model."""

    normalized_model_name = registered_model_name.strip()
    normalized_alias = alias.strip()
    normalized_run_name = run_name.strip()

    if not normalized_model_name:
        raise ValueError(
            "registered_model_name cannot be empty."
        )

    if not normalized_alias:
        raise ValueError(
            "alias cannot be empty."
        )

    if not normalized_run_name:
        raise ValueError(
            "run_name cannot be empty."
        )

    if input_example.empty:
        raise ValueError(
            "input_example cannot be empty."
        )

    validated_artifacts = _validate_artifacts(
        artifact_paths
    )

    probability_example = np.asarray(
        model.predict_proba(input_example),
        dtype=np.float64,
    )

    if (
        probability_example.ndim != 2
        or probability_example.shape[1] < 2
    ):
        raise ValueError(
            "The champion model must return binary probabilities."
        )

    signature = infer_signature(
        input_example,
        probability_example,
    )

    prepared_technical_metrics = _prepare_metrics(
        prefix="technical",
        metrics=technical_metrics,
    )

    prepared_business_metrics = _prepare_metrics(
        prefix="business",
        metrics=business_metrics,
    )

    with mlflow.start_run(
        run_name=normalized_run_name
    ) as active_run:
        mlflow.log_params(
            dict(parameters)
        )

        mlflow.set_tags(
            dict(tags)
        )

        mlflow.log_metrics(
            prepared_technical_metrics
        )

        mlflow.log_metrics(
            prepared_business_metrics
        )

        for artifact_path in validated_artifacts:
            mlflow.log_artifact(
                local_path=str(artifact_path),
                artifact_path="reports",
            )

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            input_example=input_example,
            signature=signature,
            serialization_format="cloudpickle",
            pyfunc_predict_fn="predict_proba",
        )

        registered_version = mlflow.register_model(
            model_uri=model_info.model_uri,
            name=normalized_model_name,
            await_registration_for=60,
        )

        run_id = active_run.info.run_id

    model_version = str(
        registered_version.version
    )

    client = MlflowClient(
        tracking_uri=mlflow.get_tracking_uri()
    )

    client.set_registered_model_alias(
        name=normalized_model_name,
        alias=normalized_alias,
        version=model_version,
    )

    client.set_model_version_tag(
        name=normalized_model_name,
        version=model_version,
        key="role",
        value="champion",
    )

    client.set_model_version_tag(
        name=normalized_model_name,
        version=model_version,
        key="source_run_id",
        value=run_id,
    )

    return ChampionRunResult(
        run_id=run_id,
        model_uri=model_info.model_uri,
        registered_model_name=(
            normalized_model_name
        ),
        registered_model_version=model_version,
        alias=normalized_alias,
    )


def _prepare_metrics(
    prefix: str,
    metrics: Mapping[str, MetricValue],
) -> dict[str, float]:
    """Validate metrics and add a category prefix."""

    prepared_metrics: dict[str, float] = {}

    for metric_name, metric_value in metrics.items():
        numeric_value = float(metric_value)

        if not np.isfinite(numeric_value):
            raise ValueError(
                f"Metric {metric_name} must be finite."
            )

        prepared_metrics[
            f"{prefix}_{metric_name}"
        ] = numeric_value

    return prepared_metrics


def _validate_artifacts(
    artifact_paths: Sequence[Path],
) -> list[Path]:
    """Confirm all expected report artifacts exist."""

    validated_paths: list[Path] = []

    for artifact_path in artifact_paths:
        resolved_path = artifact_path.resolve()

        if not resolved_path.is_file():
            raise FileNotFoundError(
                f"MLflow artifact does not exist: "
                f"{resolved_path}"
            )

        validated_paths.append(
            resolved_path
        )

    return validated_paths