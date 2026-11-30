"""Versioned, non-secret preferences at the fixed per-user anchor."""

import os
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from here.output.ownership import FileLease
from here.output.paths import (
    reserve_artifact_path,
    session_artifact_path,
    validate_session_directory,
)
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

DEFAULT_INTELLIGENCE_MODEL = "gpt-6-luna"


class SettingsUnreadable(ValueError):
    """The fixed settings file could not be read safely."""


class PreferencesConflict(ValueError):
    """The stored library selection changed before activation."""


class RelocatedRoot(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    path: Path
    directory_identity: tuple[int, int]
    catalog_identity: tuple[int, int]


class RetainedLibrary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    source: RelocatedRoot
    destination: RelocatedRoot
    sessions_roots: tuple[Path, ...]
    meeting_fingerprints: dict[str, tuple[str, str]]


class Preferences(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    schema_version: Literal[1] = 1
    data_dir: Path | None = None
    implicit_env_file: Path | None = None
    retained_library: RetainedLibrary | None = None
    pending_relocated_deletions: tuple[str, ...] = ()
    verified_relocated_deletions: tuple[str, ...] = ()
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
        if {
            "retained_library",
            "pending_relocated_deletions",
            "verified_relocated_deletions",
        } & changes.keys():
            raise ValueError("Relocation state requires an authorized operation.")
        return self._update(changes)

    def complete_first_run(self, accent: str) -> Preferences:
        """Create preferences if absent, otherwise return the committed snapshot."""
        return self._update({"accent": accent}, only_if_missing=True)

    def activate_library(
        self,
        data_dir: Path,
        implicit_env_file: Path,
        *,
        expected: Preferences,
        retained_library: RetainedLibrary | None = None,
        on_commit: Callable[[], None] | None = None,
    ) -> Preferences:
        """Publish both paths and call the non-raising commit hook before cleanup."""
        return self._update(
            {
                "data_dir": data_dir,
                "implicit_env_file": implicit_env_file,
                "retained_library": retained_library,
                "verified_relocated_deletions": (),
            },
            expected=expected,
            on_commit=on_commit,
        )

    def record_relocated_deletion(
        self, expected: Preferences, meeting_id: str, phase: Literal["pending", "verified", "done"]
    ) -> Preferences:
        return self._update({}, expected=expected, deletion=(meeting_id, phase))

    def _update(
        self,
        changes: dict[str, object],
        *,
        expected: Preferences | None = None,
        deletion: tuple[str, Literal["pending", "verified", "done"]] | None = None,
        on_commit: Callable[[], None] | None = None,
        only_if_missing: bool = False,
    ) -> Preferences:
        directory = self._path.parent
        validate_session_directory(directory)
        directory.mkdir(parents=True, exist_ok=True)
        lease = FileLease(directory / "settings.lock")
        try:
            current = self.load()
            if only_if_missing and "schema_version" in current.model_fields_set:
                return current
            if expected is not None and (
                current.data_dir,
                current.implicit_env_file,
                current.retained_library,
            ) != (
                expected.data_dir,
                expected.implicit_env_file,
                expected.retained_library,
            ):
                raise PreferencesConflict("Here library settings changed before activation.")
            if "retained_library" in changes and current.pending_relocated_deletions:
                raise PreferencesConflict("A retained meeting deletion is still pending.")
            if deletion is not None:
                meeting_id, phase = deletion
                retained = current.retained_library
                if retained is None or meeting_id not in retained.meeting_fingerprints:
                    raise PreferencesConflict("The meeting has no retained relocation record.")
                identities = set(current.pending_relocated_deletions)
                if phase == "pending":
                    identities.add(meeting_id)
                elif phase == "verified":
                    if meeting_id not in identities:
                        raise PreferencesConflict("The retained meeting deletion is not pending.")
                    verified = {*current.verified_relocated_deletions, meeting_id}
                    changes["verified_relocated_deletions"] = tuple(sorted(verified))
                elif meeting_id in current.verified_relocated_deletions:
                    identities.discard(meeting_id)
                else:
                    raise PreferencesConflict("The retained meeting deletion is unverified.")
                changes["pending_relocated_deletions"] = tuple(sorted(identities))
            try:
                updated = Preferences.model_validate({**current.model_dump(), **changes})
            except ValidationError:
                raise ValueError("Invalid Here settings update.") from None

            staged = reserve_artifact_path(self._path, ".stage")
            try:
                with staged.open("w", encoding="utf-8", newline="\n") as stream:
                    stream.write(updated.model_dump_json(indent=2) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                destination = session_artifact_path(directory, self._path.name)
                staged.replace(destination)
                if on_commit is not None:
                    on_commit()
            finally:
                staged.unlink(missing_ok=True)
            return updated
        finally:
            lease.close()
