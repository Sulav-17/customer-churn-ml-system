import logging

from churn_prediction.core.config import get_settings


def configure_logging() -> None:
    """Configure consistent logging for the application."""

    settings = get_settings()

    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        force=True,
    )