import pytest

from ai_use_detection.config.settings import Settings


def test_settings_use_safe_defaults(monkeypatch):
    monkeypatch.delenv("APP_ENV", raising=False)
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    settings = Settings.from_environment()
    assert settings.app_env == "development"
    assert settings.log_level == "INFO"


def test_settings_reject_unknown_log_level(monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "VERBOSE")
    with pytest.raises(ValueError):
        Settings.from_environment()
