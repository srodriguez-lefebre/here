"""Verified, explicitly admitted cutover of a local library generation."""

from __future__ import annotations

import os
import shutil
import sqlite3
import sys
from collections.abc import Callable
from contextlib import AbstractContextManager, ExitStack, closing, suppress
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from typing import Literal

from here.config.paths import _implicit_env_file, configuration_paths
from here.config.preferences import PreferencesService
from here.memory.artifacts import file_hash, managed_path, read_artifacts
from here.memory.database import Busy, LibraryConnection, LibraryError, _check
from here.memory.repository import MemoryRepository
from here.memory.service import MemoryService, _deletion_registry, _is_uuid, catalog_read_view
from here.output.ownership import FileLease, LeaseBusy
from here.output.paths import (
    _directory_identity,
    _is_redirect,
    session_artifact_path,
    validate_session_directory,
)

Admission = Callable[[Path], AbstractContextManager[None]]


@dataclass(frozen=True, slots=True)
class MigrationProgress:
    phase: Literal["snapshot", "copy", "verify", "activate"]
    completed_files: int = 0
    total_files: int = 0


@dataclass(frozen=True, slots=True)
class MigrationResult:
    status: Literal["completed", "blocked", "failed", "cancelled"]
    message: str | None = None


class _Blocked(Exception):
    pass


class _Cancelled(Exception):
    pass


def _directory(path: Path) -> Path:
    validate_session_directory(path)
    return path.resolve()


def _check_target(source: Path, target: Path, installed: Path | None) -> None:
    if (
        target.is_relative_to(source)
        or source.is_relative_to(target)
        or (installed is not None and target.is_relative_to(installed))
    ):
        raise _Blocked("Choose a separate library location outside the installation.")
    if target.exists() and any(entry.name != ".env" for entry in target.iterdir()):
        raise _Blocked("The destination already contains files.")
    if not target.parent.is_dir():
        raise _Blocked("The destination parent is unavailable.")


def _retain_owners(directory: Path, leases: ExitStack) -> None:
    validate_session_directory(directory)
    if not directory.exists():
        return
    for entry in sorted(directory.iterdir()):
        if entry.suffix != ".lock" or not _is_uuid(entry.stem):
            raise _Blocked("An unrecognized owner prevents verification.")
        lease = FileLease(session_artifact_path(directory, entry.name), timeout=0, create=False)
        leases.callback(lease.close)


def _nonempty_directory(path: Path) -> bool:
    validate_session_directory(path)
    return path.exists() and next(path.iterdir(), None) is not None


def _record_file(
    root: Path, files: dict[str, str], path: Path, expected: str | None = None
) -> None:
    relative = path.relative_to(root).as_posix()
    digest = file_hash(managed_path(root, relative))
    if (expected is not None and digest != expected) or files.get(relative, digest) != digest:
        raise _Blocked("Managed evidence differs from its registered hash.")
    files[relative] = digest


def _source_inventory(
    memory: MemoryService, repo: MemoryRepository, sessions_roots: tuple[Path, ...]
) -> dict[str, str]:
    source = repo.library.data_dir
    records, stages = _deletion_registry(source, preflight_under_lock=True)
    if (
        stages
        or any(record.phase != "complete" for record in records)
        or repo.library.execute(
            "SELECT 1 FROM pending_operations WHERE phase='prepared' LIMIT 1"
        ).fetchone()
        or repo.library.execute(
            "SELECT 1 FROM meetings WHERE status IN ('recording','processing','deleting') LIMIT 1"
        ).fetchone()
        or _nonempty_directory(source / ".staging")
        or any(_nonempty_directory(root / ".captures") for root in sessions_roots)
    ):
        raise _Blocked("Pending library work must settle before moving the library.")

    files: dict[str, str] = {}
    for record in records:
        _record_file(source, files, source / ".deletions" / f"{record.meeting_id}.json")
        for origin, _ in record.origins:
            original = Path(origin)
            if original.is_relative_to(source / "sessions"):
                validate_session_directory(original)
                if original.exists():
                    raise _Blocked("A suppressed managed origin still needs local cleanup.")

    for row in repo.library.execute("SELECT id FROM meetings ORDER BY id"):
        identity = row[0]
        if not _is_uuid(identity):
            raise _Blocked("A catalog meeting has an invalid identity.")
        registration = memory._delete_inventory(repo, identity)
        for relative, digest in registration["files"].items():
            path = managed_path(source, relative)
            if not path.exists():
                raise _Blocked("A registered publication artifact is missing.")
            _record_file(source, files, path, digest)

    for row in repo.library.execute("SELECT relative_path,sha256 FROM audio_assets"):
        relative, digest = row
        if files.get(relative) != digest:
            raise _Blocked("Published audio lacks a verified managed copy.")

    for path in repo.library.managed_backup_paths():
        _record_file(source, files, path)

    _add_managed_sessions(source, repo, files)
    return files


def _add_managed_sessions(source: Path, repo: MemoryRepository, files: dict[str, str]) -> None:
    sessions = source / "sessions"
    validate_session_directory(sessions)
    if not sessions.exists():
        return

    # Recovery discovers immediate children. Retain its pending-work boundary
    # without traversing unknown directories for possible nested sessions.
    for directory in sorted(sessions.iterdir()):
        if directory.name.startswith("."):
            continue
        if not _is_redirect(directory.lstat()) and directory.is_dir():
            marker = session_artifact_path(directory, "memory_pending.json")
            if marker.exists():
                raise _Blocked("A native session still needs publication recovery.")

    registrations: dict[str, set[tuple[str, str]]] = {}
    for origin, identity, fingerprint in repo.library.execute(
        "SELECT origin_path,meeting_id,origin_fingerprint FROM ingest_sources ORDER BY origin_path"
    ):
        relative = Path(origin)
        if not relative.is_absolute() or not relative.is_relative_to(sessions):
            continue
        relative = relative.relative_to(sessions)
        if not relative.parts or relative.parts[0].startswith("."):
            continue
        registrations.setdefault(origin, set()).add((identity, fingerprint))

    for origin, identities in registrations.items():
        relative = Path(origin).relative_to(source).as_posix()
        directory = managed_path(source, relative, directory=True)
        if not directory.exists():
            # Catalog provenance can outlive a removed native origin.
            continue
        marker = session_artifact_path(directory, "memory_pending.json")
        if marker.exists():
            raise _Blocked("A native session still needs publication recovery.")
        artifacts = read_artifacts(directory)
        if (
            artifacts.origin_path != origin
            or (artifacts.metadata.meeting_id, artifacts.fingerprint) not in identities
        ):
            raise _Blocked("A managed native session could not be verified against its catalog.")
        for name, digest in artifacts.files:
            _record_file(source, files, directory / name, digest)


def _sync_file(path: Path) -> None:
    # Windows requires a writable handle for FlushFileBuffers.
    with path.open("r+b") as stream:
        os.fsync(stream.fileno())


def _sync_directory(path: Path) -> None:
    if os.name != "nt":
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _verify_files(root: Path, files: dict[str, str]) -> None:
    if any(file_hash(managed_path(root, relative)) != digest for relative, digest in files.items()):
        raise _Blocked("Copied library files could not be verified.")


def _backup(source: LibraryConnection, destination: Path, check_cancel: Callable[[], None]) -> None:
    def backup_progress(status: int, _remaining: int, _total: int) -> None:
        check_cancel()
        if status in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            raise _Blocked("The catalog could not be snapshotted while it was busy.")

    with closing(sqlite3.connect(destination)) as target:
        source.connection.backup(target, pages=128, progress=backup_progress)
        target.execute("PRAGMA journal_mode=DELETE")
        _check(target)
    _sync_file(destination)


def _remove_installed_file(path: Path, identity: tuple[int, int]) -> None:
    try:
        info = session_artifact_path(path.parent, path.name).lstat()
        if (info.st_dev, info.st_ino) == identity:
            path.unlink()
    except (OSError, ValueError):
        pass  # An unverified replacement is outside this operation's cleanup authority.


def _remove_installed_directory(path: Path, identity: tuple[int, int]) -> None:
    with suppress(OSError, ValueError):
        validate_session_directory(path)
        if _directory_identity(path) == identity:
            path.rmdir()


def _publish(target: Path, stage: Path, files: dict[str, str], rollback: ExitStack) -> None:
    directories = {Path(relative).parent for relative in files}
    directories.update(parent for directory in tuple(directories) for parent in directory.parents)
    for relative in sorted(directories, key=lambda path: (len(path.parts), path)):
        directory = target / relative
        validate_session_directory(directory)
        if directory != target or not target.exists():
            directory.mkdir()
            identity = _directory_identity(directory)
            rollback.callback(_remove_installed_directory, directory, identity)

    for relative in files:
        destination = managed_path(target, relative)
        with destination.open("xb") as stream:
            info = os.fstat(stream.fileno())
        rollback.callback(_remove_installed_file, destination, (info.st_dev, info.st_ino))
        staged = managed_path(stage, relative)
        info = staged.lstat()
        os.replace(staged, destination)
        rollback.callback(_remove_installed_file, destination, (info.st_dev, info.st_ino))

    for relative in sorted(directories, key=lambda path: -len(path.parts)):
        _sync_directory(target / relative)
    _sync_directory(target.parent)


class MigrateDataRoot:
    def __init__(self, memory: MemoryService, *, admission: Admission | None = None) -> None:
        self._memory = memory
        self._admission = admission

    def run(
        self,
        destination: Path,
        *,
        progress: Callable[[MigrationProgress], None] | None = None,
        cancellation: Event | None = None,
    ) -> MigrationResult:
        def check_cancel() -> None:
            if cancellation is not None and cancellation.is_set():
                raise _Cancelled

        def notify(update: MigrationProgress) -> None:
            if progress is not None:
                progress(update)
            check_cancel()

        activated = False
        try:
            check_cancel()
            configuration = configuration_paths()
            source = _directory(self._memory.data_dir)
            if os.environ.get("HERE_DATA_DIR") or _directory(configuration.data_dir) != source:
                raise _Blocked("The active library selection prevents this move.")
            target = _directory(destination.absolute())
            installed = (
                Path(sys.executable).resolve().parent
                if getattr(sys, "frozen", False)
                else None
            )
            _check_target(source, target, installed)
            admission = self._admission
            if admission is None:
                raise _Blocked("Local library work could not be drained.")

            with admission(source), ExitStack() as owners:
                previous_env = _implicit_env_file(source, configuration.preferences).absolute()
                source_identity = _directory_identity(source)
                database = managed_path(source, "library.sqlite3")
                for suffix in ("-wal", "-shm", "-journal"):
                    session_artifact_path(source, database.name + suffix)
                connection = owners.enter_context(
                    closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True))
                )
                connection.row_factory = sqlite3.Row
                library = LibraryConnection(connection, source)
                suppression = owners.enter_context(catalog_read_view(library))
                sessions_roots = tuple(
                    sorted({source / "sessions", *self._memory._sessions_roots.values()})
                )
                for root in sessions_roots:
                    _retain_owners(root / ".capture_owners", owners)
                _retain_owners(source / ".owners", owners)
                repo = MemoryRepository(library)
                if any(
                    repo.get_meeting(identity) is not None
                    for identity in suppression.suppressed_meeting_ids
                ):
                    raise _Blocked("Suppressed catalog rows still need local cleanup.")
                files = _source_inventory(self._memory, repo, sessions_roots)
                notify(MigrationProgress("snapshot", total_files=len(files)))

                with TemporaryDirectory(prefix=".here-move-", dir=target.parent) as work:
                    stage = Path(work)
                    staged_database = stage / database.name
                    _backup(library, staged_database, check_cancel)
                    for index, (relative, digest) in enumerate(files.items(), start=1):
                        copy = managed_path(stage, relative)
                        copy.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(managed_path(source, relative), copy)
                        _sync_file(copy)
                        if file_hash(copy) != digest:
                            raise _Blocked("A managed file changed during copying.")
                        notify(MigrationProgress("copy", index, len(files)))

                    notify(MigrationProgress("verify", len(files), len(files)))
                    result_files = {**files, database.name: file_hash(staged_database)}
                    _verify_files(stage, result_files)
                    _check_target(source, _directory(target), installed)
                    with ExitStack() as rollback:
                        _publish(target, stage, result_files, rollback)
                        notify(MigrationProgress("activate", len(files), len(files)))
                        _verify_files(target, result_files)
                        if (
                            _directory_identity(source) != source_identity
                            or _source_inventory(self._memory, repo, sessions_roots) != files
                            or os.environ.get("HERE_DATA_DIR")
                        ):
                            raise _Blocked("The active library changed during the move.")
                        check_cancel()
                        PreferencesService().activate_library(
                            target, previous_env, expected=configuration.preferences
                        )
                        activated = True
                        rollback.pop_all()
            return MigrationResult("completed")
        except _Cancelled:
            return MigrationResult("cancelled")
        except _Blocked as error:
            return MigrationResult("blocked", str(error))
        except (Busy, LeaseBusy):
            return MigrationResult("blocked", "Other local work still owns the library.")
        except (OSError, ValueError, sqlite3.Error, LibraryError):
            if activated:
                return MigrationResult(
                    "completed", "The library moved, but cleanup was incomplete."
                )
            return MigrationResult("failed", "The library could not be moved safely.")
