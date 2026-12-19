"""Versioned, non-secret preferences at the fixed per-user anchor."""

import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal, get_args

from here.output.ownership import FileLease
from here.output.paths import (
    reserve_artifact_path,
    session_artifact_path,
    validate_artifact_filename,
    validate_session_directory,
)
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

DEFAULT_INTELLIGENCE_MODEL = "gpt-6-luna"
DEFAULT_INDICATOR_TRANSPARENCY = 12
MAX_INDICATOR_TRANSPARENCY = 85
LogLevel = Literal["TRACE", "DEBUG", "INFO", "SUCCESS", "WARNING", "ERROR", "CRITICAL"]
LOG_LEVELS = frozenset(get_args(LogLevel))


class SettingsUnreadable(ValueError):
    """The fixed settings file could not be read safely."""


class PreferencesConflict(ValueError):
    """The stored library selection changed before activation."""


def _replace_preferences(
    staged: Path, destination: Path, before_replace: Callable[[], None] | None
) -> None:
    # A normal Windows reader can temporarily prevent an atomic replacement.
    # Keep the settings writer lease and the same staged bytes until it closes.
    deadline = time.monotonic() + 0.25
    while True:
        source = session_artifact_path(staged.parent, staged.name)
        target = session_artifact_path(destination.parent, destination.name)
        if before_replace is not None:
            before_replace()
        try:
            source.replace(target)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33) or time.monotonic() >= deadline:
                if before_replace is not None:
                    before_replace()
                raise
            time.sleep(0.01)


class RelocatedRoot(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    path: Path
    directory_identity: tuple[int, int]
    catalog_identity: tuple[int, int]


class RetainedMeeting(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    inventory_digest: str
    revisions_digest: str
    origins_digest: str
    native_custody: tuple[str, tuple[int, int], tuple[int, int]] | None = None

    @field_validator("native_custody")
    @classmethod
    def _validate_native_custody(
        cls, value: tuple[str, tuple[int, int], tuple[int, int]] | None
    ) -> tuple[str, tuple[int, int], tuple[int, int]] | None:
        if value is not None:
            relative, source, destination = value
            session_root, separator, name = relative.partition("/")
            if session_root != "sessions" or not separator or name.startswith("."):
                raise ValueError("Invalid retained capture location.")
            validate_artifact_filename(name)
            if any(device < 0 or inode <= 0 for device, inode in (source, destination)):
                raise ValueError("Invalid retained capture identity.")
        return value

    def catalog_fingerprints(self) -> tuple[str, str, str]:
        return self.inventory_digest, self.revisions_digest, self.origins_digest


class RetainedLibrary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    source: RelocatedRoot
    destination: RelocatedRoot
    sessions_roots: tuple[Path, ...]
    meeting_fingerprints: dict[str, RetainedMeeting]


class Preferences(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    schema_version: Literal[1] = 1
    data_dir: Path | None = None
    implicit_env_file: Path | None = None
    retained_library: RetainedLibrary | None = None
    retained_history: tuple[RetainedLibrary, ...] = ()
    pending_relocated_deletions: tuple[str, ...] = ()
    accent: str = Field(default="#6c63ff", pattern=r"^#[0-9a-fA-F]{6}$")
    indicator_transparency: int = Field(
        default=DEFAULT_INDICATOR_TRANSPARENCY,
        ge=0,
        le=MAX_INDICATOR_TRANSPARENCY,
        strict=True,
        # Keep the existing file readable by older builds at the default setting.
        exclude_if=lambda value: value == DEFAULT_INDICATOR_TRANSPARENCY,
    )
    close_to_tray: bool = False
    launch_at_login: bool = False
    intelligence_mode: Literal["local", "provider"] = "local"
    intelligence_model: str = Field(default=DEFAULT_INTELLIGENCE_MODEL, min_length=1)
    log_level: LogLevel = "INFO"
    retention: Literal["manual"] = "manual"

    @field_validator("data_dir", "implicit_env_file")
    @classmethod
    def _absolute_path(cls, value: Path | None) -> Path | None:
        if value is not None and (not value.is_absolute() or "\0" in str(value)):
            raise ValueError("Expected an absolute path")
        return value

    @property
    def retained_moves(self) -> tuple[RetainedLibrary, ...]:
        if self.retained_library is None:
            return ()
        return (*self.retained_history, self.retained_library)

    @model_validator(mode="after")
    def _validate_retained_chain(self) -> "Preferences":
        moves = self.retained_moves
        if not moves:
            if self.retained_history or self.pending_relocated_deletions:
                raise ValueError("Missing current library move receipt.")
            return self
        if any(
            previous.destination != following.source
            for previous, following in zip(moves, moves[1:])
        ):
            raise ValueError("Library move receipts do not form a chain.")
        roots = (moves[0].source, *(move.destination for move in moves))
        if self.data_dir != moves[-1].destination.path:
            raise ValueError("The library selection does not match the latest verified move.")
        if (
            any(
                not root.path.is_absolute() or ".." in root.path.parts or "\0" in str(root.path)
                for root in roots
            )
            or len({root.path for root in roots}) != len(roots)
            or len({root.directory_identity for root in roots}) != len(roots)
        ):
            raise ValueError("Library move receipts contain an invalid or repeated location.")
        if any(
            not any(identity in move.meeting_fingerprints for move in moves)
            for identity in self.pending_relocated_deletions
        ):
            raise ValueError("Pending deletion has no library move receipt.")
        return self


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
            "retained_history",
            "pending_relocated_deletions",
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
        before_replace: Callable[[], None] | None = None,
        on_commit: Callable[[], None] | None = None,
    ) -> Preferences:
        """Publish both paths and call the non-raising commit hook before cleanup."""
        return self._update(
            {
                "data_dir": data_dir,
                "implicit_env_file": implicit_env_file,
                "retained_library": retained_library,
            },
            expected=expected,
            before_replace=before_replace,
            on_commit=on_commit,
        )

    def record_relocated_deletion(
        self, expected: Preferences, meeting_id: str, *, pending: bool
    ) -> Preferences:
        return self._update({}, expected=expected, deletion=(meeting_id, pending))

    def _update(
        self,
        changes: dict[str, object],
        *,
        expected: Preferences | None = None,
        deletion: tuple[str, bool] | None = None,
        before_replace: Callable[[], None] | None = None,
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
                current.retained_moves,
            ) != (
                expected.data_dir,
                expected.implicit_env_file,
                expected.retained_moves,
            ):
                raise PreferencesConflict("Here library settings changed before activation.")
            if "retained_library" in changes:
                if current.pending_relocated_deletions:
                    raise PreferencesConflict("A retained meeting deletion is still pending.")
                if current.retained_moves and changes["retained_library"] is None:
                    raise PreferencesConflict("The existing library move chain must be retained.")
                changes["retained_history"] = current.retained_moves
            if deletion is not None:
                meeting_id, pending = deletion
                if not any(
                    meeting_id in move.meeting_fingerprints for move in current.retained_moves
                ):
                    raise PreferencesConflict("The meeting has no retained relocation record.")
                identities = set(current.pending_relocated_deletions)
                if pending:
                    identities.add(meeting_id)
                else:
                    identities.discard(meeting_id)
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
                _replace_preferences(staged, self._path, before_replace)
                if on_commit is not None:
                    on_commit()
            finally:
                staged.unlink(missing_ok=True)
            return updated
        finally:
            lease.close()
