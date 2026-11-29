"""Environment-based application settings."""

import os
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Settings:
    """Immutable application settings."""

    app_env: str = "development"
    log_level: str = "INFO"

    @classmethod
    def from_environment(cls) -> "Settings":
        """Build settings from environment variables."""
        app_env = os.getenv("APP_ENV", "development").strip().lower()
        log_level = os.getenv("LOG_LEVEL", "INFO").strip().upper()
        allowed_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}

        if log_level not in allowed_levels:
            raise ValueError(f"Unsupported LOG_LEVEL: {log_level}")
        if not app_env:
            raise ValueError("APP_ENV must not be empty")

        return cls(app_env=app_env, log_level=log_level)
