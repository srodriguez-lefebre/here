from collections.abc import Callable
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from typing import Literal, ParamSpec, TypeVar

from here.config.paths import (
    ConfigurationPaths,
    _operation_paths,
    configuration_paths,
    is_development,
)
from here.config.preferences import DEFAULT_INTELLIGENCE_MODEL
from pydantic import PrivateAttr, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    OPENAI_API_KEY: SecretStr | None = None
    TRANSCRIPTIONS_DIR: Path = Path("sessions")
    PULSE_SERVER: str | None = None
    TRANSCRIPTION_MODEL: str = "gpt-4o-transcribe-diarize"
    ALT_TRANSCRIPTION_MODEL: str = "gpt-4o-transcribe"
    CLEANUP_MODEL: str = "gpt-4.1-mini"
    CLEANUP_ENABLED: bool = False
    INTELLIGENCE_MODEL: str = DEFAULT_INTELLIGENCE_MODEL
    INTELLIGENCE_MODE: Literal["local", "provider"] = "local"

    model_config = SettingsConfigDict(
        env_file_encoding="utf-8",
        extra="ignore",
    )
    _configuration_paths: ConfigurationPaths = PrivateAttr()
    _selected_env_file: Path | None = PrivateAttr()

    def __init__(self, **values: object) -> None:
        snapshot = configuration_paths()
        values.setdefault("_env_file", snapshot.env_file)
        super().__init__(**values)
        self._configuration_paths = snapshot
        source = values["_env_file"]
        self._selected_env_file = Path(source) if isinstance(source, (str, Path)) else None
        if is_development() and self.OPENAI_API_KEY is None and not snapshot.env_file.exists():
            # Use only the existing per-user key. Do not inherit paths, preferences or consent.
            from dotenv import dotenv_values

            shared = snapshot.data_dir.parent / "here" / ".env"
            if shared.is_file() and not shared.is_symlink():
                key = dotenv_values(shared, interpolate=False).get("OPENAI_API_KEY")
                if key:
                    self.OPENAI_API_KEY = SecretStr(key)

        # Supply defaults only when no constructor, process or dotenv source set the field.
        defaults = {
            "TRANSCRIPTIONS_DIR": snapshot.data_dir / "sessions",
            "INTELLIGENCE_MODEL": snapshot.preferences.intelligence_model,
            "INTELLIGENCE_MODE": snapshot.preferences.intelligence_mode,
        }
        for field, value in defaults.items():
            if field not in self.model_fields_set:
                object.__setattr__(self, field, value)


_settings_instance: Settings | None = None
_operation_settings: ContextVar[Settings | None] = ContextVar("here_settings", default=None)


def get_settings() -> Settings:
    return _operation_settings.get() or Settings()


P = ParamSpec("P")
R = TypeVar("R")


def settings_operation(function: Callable[P, R]) -> Callable[P, R]:
    """Refresh once per explicit operation; nested consumers share its snapshot."""

    @wraps(function)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
        settings = get_settings()
        token = _operation_settings.set(settings)
        paths_token = _operation_paths.set(settings._configuration_paths)
        try:
            return function(*args, **kwargs)
        finally:
            _operation_paths.reset(paths_token)
            _operation_settings.reset(token)

    return wrapped


class ProviderConfigurationError(ValueError):
    """The explicit provider operation has no configured credential."""


def require_provider_key() -> str:
    settings = get_settings()
    secret = settings.OPENAI_API_KEY
    value = secret.get_secret_value().strip() if secret is not None else ""
    if not value:
        if settings._selected_env_file is None:
            raise ProviderConfigurationError("Configure OPENAI_API_KEY in the environment")
        raise ProviderConfigurationError(
            f"Configure OPENAI_API_KEY in the environment or {settings._selected_env_file}"
        )
    return value
