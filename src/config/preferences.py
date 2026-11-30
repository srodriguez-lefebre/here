"""Versioned, non-secret preferences at the fixed per-user anchor."""

import os
from pathlib import Path
from typing import Literal

from here.output.ownership import FileLease
from here.output.paths import (
    session_artifact_path,
    staged_artifact_path,
    validate_session_directory,
)
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

DEFAULT_INTELLIGENCE_MODEL = "gpt-6-luna"


class SettingsUnreadable(ValueError):
    """The fixed settings file could not be read safely."""


class Preferences(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    schema_version: Literal[1] = 1
    data_dir: Path | None = None
    implicit_env_file: Path | None = None
    accent: str = Field(default="#6c63ff", pattern=r"^#[0-9a-fA-F]{6}$")
    close_to_tray: bool = False
    launch_at_login: bool = False
    intelligence_mode: Literal["local", "provider"] = "local"
    intelligence_model: str = Field(default=DEFAULT_INTELLIGENCE_MODEL, min_length=1)
    log_level: str = Field(default="INFO", min_length=1)
    retention: Literal["manual"] = "manual"

    @field_validator("data_dir", "implicit_env_file")
    @classmethod
    def _absolute_path(cls, value: Path | None) -> Path | None:
        if value is not None and (not value.is_absolute() or "\0" in str(value)):
            raise ValueError("Expected an absolute path")
        return value


class PreferencesService:
    def __init__(self) -> None:
        from here.config.paths import get_preferences_path

        self._path = get_preferences_path()

    def load(self) -> Preferences:
        """Read preferences without creating the anchor on first run."""
        try:
            path = session_artifact_path(self._path.parent, self._path.name)
            with path.open("rb") as stream:
                preferences = Preferences.model_validate_json(stream.read(), strict=True)
                if "schema_version" not in preferences.model_fields_set:
                    raise ValueError("Missing Here settings schema version.")
                return preferences
        except FileNotFoundError:
            return Preferences()
        except (OSError, ValueError):
            raise SettingsUnreadable("Cannot read Here settings safely.") from None

    def update(self, **changes: object) -> Preferences:
        """Merge the requested fields with the latest snapshot under the writer lease."""
        directory = self._path.parent
        validate_session_directory(directory)
        directory.mkdir(parents=True, exist_ok=True)
        lease = FileLease(directory / "settings.lock")
        try:
            current = self.load()
            try:
                updated = Preferences.model_validate({**current.model_dump(), **changes})
            except ValidationError:
                raise ValueError("Invalid Here settings update.") from None

            with staged_artifact_path(self._path) as staged:
                with staged.open("w", encoding="utf-8", newline="\n") as stream:
                    stream.write(updated.model_dump_json(indent=2) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                session_artifact_path(directory, self._path.name)
            return updated
        finally:
            lease.close()
