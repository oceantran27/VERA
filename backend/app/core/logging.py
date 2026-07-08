"""
Logging configuration for the application.
Provides configured logging formatters and handlers.
"""
import logging
import sys
from app.config import settings


def configure_logging():
    """Sets up the global logging configuration."""
    log_level = getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO)

    logging.basicConfig(
        stream=sys.stdout,
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # Suppress verbose loggers if necessary
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("litellm").setLevel(logging.WARNING)
