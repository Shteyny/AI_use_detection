"""Application bootstrap helpers."""

import logging

from ai_use_detection.config.settings import Settings


def configure_logging(settings: Settings) -> None:
    """Configure standard-library logging at application startup."""
    logging.basicConfig(
        level=getattr(logging, settings.log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
