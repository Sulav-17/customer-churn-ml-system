"""Shared application configuration."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Application settings shared across the project."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "Customer Churn ML System"

    environment: Literal[
        "development",
        "test",
        "production",
    ] = "development"

    log_level: Literal[
        "DEBUG",
        "INFO",
        "WARNING",
        "ERROR",
        "CRITICAL",
    ] = "INFO"

    random_seed: int = 42

    data_dir: Path = PROJECT_ROOT / "data"
    artifact_dir: Path = PROJECT_ROOT / "artifacts"
    model_dir: Path = artifact_dir / "models"
    report_dir: Path = artifact_dir / "reports"
    mlflow_tracking_uri: str = (
        "sqlite:///artifacts/mlflow/mlflow.db"
    )

    mlflow_experiment_name: str = (
        "customer-churn-retention"
    )

    mlflow_artifact_dir: Path = (
        PROJECT_ROOT
        / "artifacts"
        / "mlflow"
        / "artifacts"
    )

    mlflow_registered_model_name: str = (
        "customer-churn-xgboost"
    )

@lru_cache
def get_settings() -> Settings:
    """Create the settings once and reuse them."""

    return Settings()