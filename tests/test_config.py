from churn_prediction.core.config import get_settings


def test_default_settings() -> None:
    """Verify that the project loads its default configuration."""

    settings = get_settings()

    assert settings.app_name == "Customer Churn ML System"
    assert settings.environment == "development"
    assert settings.log_level == "INFO"
    assert settings.random_seed == 42
    assert settings.data_dir.name == "data"
    assert settings.model_dir.name == "models"