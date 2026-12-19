"""Verified, explicitly admitted cutover of a local library generation."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import sys
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, ExitStack, closing, contextmanager, suppress
from copy import copy
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from typing import Any, Literal
from uuid import uuid4

from here.application.composition import RootAdmission
from here.application.recovery import validate_recovery_audio
from here.config.paths import (
    _implicit_env_file,
    _resolve_data_dir,
    configuration_paths,
    get_preferences_path,
)
from here.config.preferences import (
    Preferences,
    PreferencesService,
    RelocatedRoot,
    RetainedLibrary,
    RetainedMeeting,
    SettingsUnreadable,
)
from here.intelligence.assistant_settings import project_file, read_preferences
from here.memory.artifacts import (
    file_hash,
    managed_path,
    portable_completion_name,
    read_artifacts,
    read_retry_artifacts,
)
from here.memory.database import (
    Busy,
    LibraryConnection,
    LibraryError,
    _check,
    attest_backup,
    rollback_backup_receipt,
    verified_backups,
)
from here.memory.models import AudioAsset, IngestSource, PendingOperation, SettingsDeletionResult
from here.memory.native_originals import (
    NativeCustody,
    NativeDeletion,
    inventory_fingerprint,
    native_capture_noted,
)
from here.memory.repository import MemoryRepository
from here.memory.service import (
    MemoryService,
    _deletion_registry,
    _DeletionRecord,
    _is_uuid,
    _legacy_retry_parent,
    _suppressed_meeting_ids,
    _whole_library_sessions,
    catalog_read_view,
)
from here.output.metadata import SessionMetadata
from here.output.ownership import FileLease, LeaseBusy
from here.output.paths import (
    UnsafeSessionPath,
    _directory_identity,
    _is_redirect,
    session_artifact_path,
    validate_session_directory,
)
from here.output.session_writer import read_session_metadata

Admission = Callable[[Path, Path], AbstractContextManager[None]]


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


def _destination_directory(path: Path) -> Path:
    try:
        return _directory(path)
    except UnsafeSessionPath as error:
        raise _Blocked("Choose a library location without redirected paths.") from error


def _relocated_root(root: Path) -> RelocatedRoot:
    canonical = _directory(root)
    catalog = managed_path(canonical, "library.sqlite3").lstat()
    directory_identity = _directory_identity(canonical)
    if not catalog.st_ino or not directory_identity[1]:
        raise LibraryError("Stable library filesystem identity is unavailable.")
    return RelocatedRoot(
        path=canonical,
        directory_identity=directory_identity,
        catalog_identity=(catalog.st_dev, catalog.st_ino),
    )


def _fingerprint(value: object) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _meeting_fingerprints(
    repo: MemoryRepository, identity: str, inventory: dict[str, Any]
) -> RetainedMeeting:
    meeting = repo.get_meeting(identity)
    if meeting is None:
        raise LibraryError("The retained meeting has no catalog registration.")
    origins = tuple(
        sorted(
            {
                (row[0], row[1])
                for row in repo.library.execute(
                    "SELECT origin_path,origin_fingerprint FROM ingest_sources WHERE meeting_id=?",
                    (identity,),
                )
            }
        )
    )
    revisions = [
        tuple(row)
        for row in repo.library.execute(
            "SELECT id,content_hash FROM transcript_revisions WHERE meeting_id=? ORDER BY id",
            (identity,),
        )
    ]
    return RetainedMeeting(
        inventory_digest=_fingerprint(inventory),
        revisions_digest=_fingerprint((meeting.active_revision_id, revisions)),
        origins_digest=_fingerprint(origins),
    )


def _move_custody(
    move: RetainedLibrary | None,
    identity: str,
    *,
    destination: bool,
    predecessor: RetainedLibrary | None = None,
) -> NativeCustody | None:
    proof = move.meeting_fingerprints.get(identity) if move is not None else None
    if proof is None or proof.native_custody is None:
        return None
    relative, source_identity, destination_identity = proof.native_custody
    earlier = predecessor.meeting_fingerprints.get(identity) if predecessor is not None else None
    if earlier is not None and earlier.native_custody is not None:
        earlier_relative, _, earlier_destination = earlier.native_custody
        if (relative, source_identity) != (earlier_relative, earlier_destination):
            return None
    return NativeCustody(relative, destination_identity if destination else source_identity)


def native_retry_custody(memory: MemoryService, identity: str) -> NativeCustody | None:
    """Supply the current configured generation's verified native receipt to its producer."""
    configuration = configuration_paths()
    moves = configuration.preferences.retained_moves
    if (
        configuration.preferences_error is not None
        or not moves
        or configuration.data_dir != memory.data_dir
        or moves[-1].destination.path != memory.data_dir
        or _relocated_root(memory.data_dir) != moves[-1].destination
    ):
        return None
    return _move_custody(
        moves[-1], identity, destination=True, predecessor=moves[-2] if len(moves) > 1 else None
    )


def _check_open_root(library: LibraryConnection, expected: RelocatedRoot) -> None:
    main = next(row[2] for row in library.execute("PRAGMA database_list") if row[1] == "main")
    if (
        Path(main) != expected.path / "library.sqlite3"
        or _relocated_root(expected.path) != expected
    ):
        raise LibraryError("The open catalog no longer matches the verified move.")


@contextmanager
def _read_relocated_root(expected: RelocatedRoot) -> Iterator[MemoryRepository]:
    if _relocated_root(expected.path) != expected:
        raise LibraryError("The library identity has changed.")
    database = managed_path(expected.path, "library.sqlite3")
    for suffix in ("-wal", "-shm", "-journal"):
        session_artifact_path(expected.path, database.name + suffix)
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        library = LibraryConnection(connection, expected.path)
        _check_open_root(library, expected)
        yield MemoryRepository(library)


class _RetainedMemory(MemoryService):
    """Require cutover evidence inside each canonical deletion catalog lock."""

    def __init__(
        self,
        retained: RetainedLibrary,
        meeting_id: str,
        predecessors: tuple[RetainedLibrary, ...],
        *,
        whole_library: bool = False,
    ) -> None:
        self._retained = retained
        self._selected = meeting_id
        root = retained.source
        if _relocated_root(root.path) != root:
            raise LibraryError("The retained library identity has changed.")
        super().__init__(root.path)
        self._delete_native_originals = True
        self._relocated_native_custody = _move_custody(
            retained,
            meeting_id,
            destination=False,
            predecessor=predecessors[-1] if predecessors else None,
        )
        self._relocated_native_roots = tuple(
            move.source.path for move in predecessors if meeting_id in move.meeting_fingerprints
        )
        sessions_roots = (
            _whole_library_sessions(root.path, retained.sessions_roots)
            if whole_library
            else retained.sessions_roots
        )
        for sessions in sessions_roots:
            self._register_sessions_root(sessions)

    @contextmanager
    def _operation_locked(self) -> Iterator[MemoryRepository]:
        root = self._retained.source
        with _read_relocated_root(root) as repo:
            self._verify_deletion_scope(repo)
        with super()._operation_locked() as repo:
            _check_open_root(repo.library, root)
            yield repo

    def _verify_deletion_scope(self, repo: MemoryRepository) -> None:
        identity = self._selected
        proof = self._retained.meeting_fingerprints[identity]
        records, _ = _deletion_registry(self.data_dir, preflight_under_lock=True)
        record = next((item for item in records if item.meeting_id == identity), None)
        rows = repo.library.execute(
            "SELECT * FROM pending_operations WHERE kind='delete' AND meeting_id=?", (identity,)
        ).fetchall()
        if record is not None and _fingerprint(record.origins) != proof.origins_digest:
            raise LibraryError("The retained tombstone differs from the verified move.")
        if not rows and (record is None or record.phase == "pending"):
            inventory = self._delete_inventory(repo, identity)
            _verify_files(self.data_dir, inventory["files"])
            if (
                _meeting_fingerprints(repo, identity, inventory).catalog_fingerprints()
                == proof.catalog_fingerprints()
            ):
                return
        elif record is not None and len(rows) == 1:
            operation = PendingOperation(**dict(rows[0]))
            if self._matches_delete_journal(repo, record, operation, proof):
                return
        raise LibraryError("The retained meeting does not match the move inventory.")

    def _matches_delete_journal(
        self,
        repo: MemoryRepository,
        record: _DeletionRecord,
        operation: PendingOperation,
        proof: RetainedMeeting,
    ) -> bool:
        if operation.phase not in {"prepared", "complete"}:
            return False
        inventory = self._validate_delete_operation(operation, record)
        del inventory["origins"]
        inventory.pop("native", None)
        if _fingerprint(inventory) != proof.inventory_digest:
            return False
        identity = record.meeting_id
        meeting = repo.get_meeting(identity)
        if meeting is not None:
            return (
                record.phase == "pending"
                and operation.phase == "prepared"
                and _meeting_fingerprints(repo, identity, inventory).catalog_fingerprints()
                == proof.catalog_fingerprints()
            )
        if repo.library.execute(
            "SELECT 1 FROM transcript_revisions WHERE meeting_id=? "
            "UNION ALL SELECT 1 FROM ingest_sources WHERE meeting_id=? LIMIT 1",
            (identity, identity),
        ).fetchone():
            return False
        if record.phase == "complete" or operation.phase == "complete":
            return (
                operation.phase == "complete"
                and not managed_path(self.data_dir, f"meetings/{identity}", directory=True).exists()
            )
        return True


def _selected_preferences(active_root: Path) -> Preferences:
    selected_root, preferences, error = _resolve_data_dir()
    if error is not None:
        raise SettingsUnreadable(error)
    if _directory(selected_root) != active_root:
        raise LibraryError("The active library changed before deletion.")
    return preferences


def _abandon_unaccepted_deletion(
    preferences_service: PreferencesService,
    preferences: Preferences,
    active_root: RelocatedRoot,
    meeting_id: str,
) -> bool:
    try:
        with _read_relocated_root(active_root) as repo, catalog_read_view(repo.library) as view:
            _check_open_root(repo.library, active_root)
            _, stages = _deletion_registry(active_root.path, preflight_under_lock=True)
            journal = repo.library.execute(
                "SELECT 1 FROM pending_operations WHERE kind='delete' AND meeting_id=? LIMIT 1",
                (meeting_id,),
            ).fetchone()
            if (
                meeting_id not in view.suppressed_meeting_ids
                and journal is None
                and not any(stage.startswith(f".{meeting_id}.json.") for stage in stages)
            ):
                preferences_service.record_relocated_deletion(
                    preferences, meeting_id, pending=False
                )
                return True
    except (OSError, ValueError, sqlite3.Error, LibraryError, LeaseBusy):
        pass
    return False


def _verify_active_deletion(
    active_root: Path, moves: tuple[RetainedLibrary, ...], meeting_id: str
) -> None:
    current = _selected_preferences(active_root)
    if (
        current.retained_moves != moves
        or meeting_id not in current.pending_relocated_deletions
        or _relocated_root(active_root) != moves[-1].destination
    ):
        raise LibraryError("The verified move changed during deletion.")


def _delete_active_meeting(
    memory: MemoryService,
    meeting_id: str,
    check_selection: Callable[[str], None],
    custody: NativeCustody | None,
    predecessors: tuple[Path, ...] = (),
) -> SettingsDeletionResult:
    # Only the hook list is operation-local. Keep the existing service behavior,
    # ownership state and derived-data purgers, and let R42 own both catalog phases.
    operation = copy(memory)
    operation.before_delete = [*memory.before_delete, check_selection]
    operation._sessions_roots = memory._sessions_roots.copy()
    operation._register_sessions_root(memory.data_dir / "sessions")
    operation._delete_native_originals = True
    operation._relocated_native_custody = custody
    operation._relocated_native_roots = predecessors
    result = operation.delete_meeting(meeting_id)
    if isinstance(result, SettingsDeletionResult):
        return result
    return SettingsDeletionResult(
        result.status,
        result.meeting_id,
        result.reason,
        result.warnings,
        result.error_category,
        (memory.data_dir,) if result.status == "pending" else (),
    )


def _retained_cleanup_pending(
    active: SettingsDeletionResult, unresolved_copies: tuple[Path, ...] = ()
) -> SettingsDeletionResult:
    warning = "Cleanup of the retained library copies remains pending."
    if unresolved_copies:
        warning = (
            f"Retained library copies still awaiting verified cleanup: {len(unresolved_copies)}."
        )
    return SettingsDeletionResult(
        "pending",
        active.meeting_id,
        "retained_cleanup_pending",
        (*active.warnings, warning),
        "io",
        (*active.pending_roots, *unresolved_copies),
    )


def delete_relocated_meeting(memory: MemoryService, meeting_id: str) -> SettingsDeletionResult:
    """Apply an explicitly confirmed Settings deletion across the verified move chain."""
    memory._identity(meeting_id)
    preferences_service = PreferencesService()
    admission = RootAdmission()
    active_root = _directory(memory.data_dir)
    _selected_preferences(active_root)
    with admission.work(active_root), ExitStack() as reservation:
        preferences = _selected_preferences(active_root)
        moves = preferences.retained_moves
        active_identity = (
            _directory_identity(active_root) if moves and active_root.exists() else None
        )
        if any(
            active_root == move.source.path or active_identity == move.source.directory_identity
            for move in moves
        ):
            raise LibraryError("A superseded library cannot be used for deletion directly.")
        # Each cutover records the complete roster it actually copied.
        eligible = tuple(
            move for move in reversed(moves) if meeting_id in move.meeting_fingerprints
        )
        active_generation = (
            moves[-1].destination if moves and active_root == moves[-1].destination.path else None
        )
        if active_generation is not None and _relocated_root(active_root) != active_generation:
            raise LibraryError("The active library no longer matches the verified move.")
        custody = _move_custody(
            moves[-1] if active_generation is not None else None,
            meeting_id,
            destination=True,
            predecessor=moves[-2] if len(moves) >= 2 else None,
        )
        if active_generation is None or not eligible:

            def check_selection(_meeting_id: str) -> None:
                if _selected_preferences(active_root).retained_moves != moves or (
                    active_generation is not None
                    and _relocated_root(active_root) != active_generation
                ):
                    raise LibraryError("The verified move changed before deletion.")

            return _delete_active_meeting(memory, meeting_id, check_selection, custody)
        lease_path = get_preferences_path().parent / f"relocated-delete-{meeting_id}.lock"
        reservation.callback(FileLease(lease_path).close)
        preferences = _selected_preferences(active_root)
        if preferences.retained_moves != moves:
            raise LibraryError("The verified move changed before deletion.")
        preferences = preferences_service.record_relocated_deletion(
            preferences, meeting_id, pending=True
        )
        try:
            active = _delete_active_meeting(
                memory,
                meeting_id,
                lambda identity: _verify_active_deletion(active_root, moves, identity),
                custody,
                tuple(move.source.path for move in eligible),
            )
        except (OSError, ValueError, sqlite3.Error, LibraryError, LeaseBusy):
            _abandon_unaccepted_deletion(
                preferences_service, preferences, active_generation, meeting_id
            )
            raise
        if active.status == "rejected":
            if _abandon_unaccepted_deletion(
                preferences_service, preferences, active_generation, meeting_id
            ):
                return active
            return _retained_cleanup_pending(active, tuple(move.source.path for move in eligible))
        if active.status == "pending" and active.reason == "hook_failed":
            return replace(
                active,
                pending_roots=(*active.pending_roots, *(move.source.path for move in eligible)),
            )

        return _delete_retained_copies(
            admission, preferences_service, preferences, eligible, active_root, meeting_id, active
        )


def _delete_retained_copies(
    admission: RootAdmission,
    preferences_service: PreferencesService,
    preferences: Preferences,
    eligible: tuple[RetainedLibrary, ...],
    active_root: Path,
    meeting_id: str,
    active: SettingsDeletionResult,
) -> SettingsDeletionResult:
    moves = preferences.retained_moves
    remaining = []
    warnings = list(active.warnings)
    for retained in eligible:
        source = retained.source.path
        try:
            _verify_active_deletion(active_root, moves, meeting_id)
            with admission.relocation(source, source):
                _verify_active_deletion(active_root, moves, meeting_id)
                predecessors = moves[: moves.index(retained)]
                previous = _RetainedMemory(retained, meeting_id, predecessors).delete_meeting(
                    meeting_id
                )
        except (OSError, ValueError, sqlite3.Error, LibraryError, LeaseBusy, _Blocked):
            remaining.append(source)
            continue
        if previous.status == "completed":
            warnings.extend(previous.warnings)
        else:
            remaining.append(source)
    if remaining:
        return _retained_cleanup_pending(active, tuple(remaining))
    if active.status != "completed":
        return active
    try:
        _verify_active_deletion(active_root, moves, meeting_id)
        preferences_service.record_relocated_deletion(preferences, meeting_id, pending=False)
    except (OSError, ValueError, sqlite3.Error, LibraryError, LeaseBusy):
        return _retained_cleanup_pending(active)
    return SettingsDeletionResult("completed", meeting_id, warnings=tuple(warnings))


LibraryDeletionStatus = Literal["completed", "pending", "rejected"]


@dataclass(frozen=True, slots=True)
class LibraryRootDeletionResult:
    root: Path
    status: LibraryDeletionStatus
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class LibraryDeletionResult:
    status: LibraryDeletionStatus
    roots: tuple[LibraryRootDeletionResult, ...]


def _whole_library_selection(root: Path) -> tuple[RetainedLibrary, ...]:
    preferences = _selected_preferences(root)
    moves = preferences.retained_moves
    active_directory = _directory_identity(root)
    if any(
        move.source.path == root or move.source.directory_identity == active_directory
        for move in moves
    ):
        raise LibraryError("A superseded library cannot be erased directly.")
    if moves and moves[-1].destination.path == root:
        if _relocated_root(root) != moves[-1].destination:
            raise LibraryError("The active library differs from the verified cutover.")
        return moves
    # An explicitly selected independent library has no authority over the
    # relocation history of a different generation.
    return ()


def _whole_library_roster(
    expected: RelocatedRoot, retained: RetainedLibrary | None = None
) -> tuple[str, ...]:
    with _read_relocated_root(expected) as repo, catalog_read_view(repo.library):
        _check_open_root(repo.library, expected)
        records, _ = _deletion_registry(expected.path, preflight_under_lock=True)
        restricted = {
            record.meeting_id for record in records if record.cleanup_scope == "whole_library"
        }
        if any(
            record.phase == "pending" and record.meeting_id not in restricted for record in records
        ) or any(
            row[0] not in restricted
            for row in repo.library.execute(
                "SELECT meeting_id FROM pending_operations WHERE kind='delete' AND phase='prepared'"
            )
        ):
            raise LibraryError("A prior local deletion must settle before whole-library erasure.")
        ids = {row[0] for row in repo.library.execute("SELECT id FROM meetings")}
        ids.update(record.meeting_id for record in records if record.phase == "pending")
        if retained is not None:
            roster = retained.meeting_fingerprints.keys()
            if ids - roster:
                raise LibraryError("The retained roster differs from its verified cutover.")
            ids.update(roster)
        if not all(_is_uuid(identity) for identity in ids):
            raise LibraryError("The library has an invalid meeting identity.")
        return tuple(sorted(ids))


def _whole_root_check(expected: RelocatedRoot, recheck_selection: Callable[[], None]) -> None:
    recheck_selection()
    if _relocated_root(expected.path) != expected:
        raise LibraryError("The deletion catalog generation changed.")


def _check_whole_library_sessions(memory: MemoryService, sessions: tuple[Path, ...]) -> None:
    records, _ = _deletion_registry(memory.data_dir)
    suppressed = {record.meeting_id for record in records}
    for root in sessions:
        _check_pending_sessions(root)
        _check_unregistered_recovery(root, {}, suppressed)


def _project_settings(repo: MemoryRepository, *, strict_io: bool = False) -> Iterator[Path]:
    """The same registered project and valid consent must authorize a move or erasure."""
    for (project,) in repo.library.execute("SELECT id FROM projects"):
        if project != "general" and not _is_uuid(project):
            raise LibraryError("The library has an invalid project identity.")
        path = project_file(repo.library.data_dir, project)
        if read_preferences(path, strict_io=strict_io) is not None:
            yield managed_path(repo.library.data_dir, path.name)


def _erase_project_settings(repo: MemoryRepository) -> None:
    for path in _project_settings(repo, strict_io=True):
        path.unlink()


def _erase_active_meetings(
    memory: MemoryService,
    expected: RelocatedRoot,
    moves: tuple[RetainedLibrary, ...],
    check: Callable[[], None],
) -> MemoryService | None:
    operation = copy(memory)
    operation._whole_delete_check = check
    operation._delete_native_originals = True
    bounded_sessions = _whole_library_sessions(expected.path, memory._sessions_roots.values())
    operation._sessions_roots = {}
    for sessions in bounded_sessions:
        operation._register_sessions_root(sessions)
    settled = True
    for identity in _whole_library_roster(expected):
        operation._relocated_native_custody = _move_custody(
            moves[-1] if moves else None,
            identity,
            destination=True,
            predecessor=moves[-2] if len(moves) >= 2 else None,
        )
        operation._relocated_native_roots = tuple(
            move.source.path for move in moves if identity in move.meeting_fingerprints
        )
        if operation.delete_meeting(identity).status != "completed":
            settled = False
    return operation if settled else None


def _erase_retained_library(
    retained: RetainedLibrary,
    predecessors: tuple[RetainedLibrary, ...],
    check: Callable[[], None],
) -> bool:
    settled = True
    for identity in _whole_library_roster(retained.source, retained):
        operation = _RetainedMemory(retained, identity, predecessors, whole_library=True)
        operation._whole_delete_check = check
        if operation.delete_meeting(identity).status != "completed":
            settled = False
    if not settled:
        return False
    cleanup = MemoryService(retained.source.path)
    cleanup._whole_delete_check = check
    bounded_sessions = _whole_library_sessions(retained.source.path, retained.sessions_roots)
    _check_whole_library_sessions(cleanup, bounded_sessions)
    return cleanup._finish_library_cleanup(_erase_project_settings)


def delete_library_data(memory: MemoryService) -> LibraryDeletionResult:
    """Erase a confirmed library and retained generations with independently verified custody."""
    root = memory.data_dir
    admission = RootAdmission()
    try:
        active_root = _directory(root)
        with admission.relocation(active_root, active_root):
            moves = _whole_library_selection(active_root)
            expected = _relocated_root(active_root)

            def check_selection() -> None:
                if _whole_library_selection(active_root) != moves:
                    raise LibraryError("The active library selection changed during erasure.")

            active_settled = False

            def erase_active() -> bool:
                nonlocal active_settled
                operation = _erase_active_meetings(
                    memory, expected, moves, lambda: _whole_root_check(expected, check_selection)
                )
                active_settled = operation is not None
                if operation is None:
                    return False
                _check_whole_library_sessions(operation, tuple(operation._sessions_roots.values()))
                return operation._finish_library_cleanup(_erase_project_settings)

            active = _library_root_result(active_root, erase_active)
            results = [active]
            # A failed active ACK or pending suppression cannot authorize work
            # on retained copies while the active meeting may still be usable.
            for index in reversed(range(len(moves))):
                retained = moves[index]

                def erase_retained() -> bool:
                    with admission.relocation(retained.source.path, retained.source.path):

                        def check_retained() -> None:
                            _whole_root_check(retained.source, check_selection)

                        check_retained()
                        return _erase_retained_library(retained, moves[:index], check_retained)

                result = (
                    _library_root_result(retained.source.path, erase_retained)
                    if active_settled
                    else LibraryRootDeletionResult(
                        retained.source.path, "pending", "active_pending"
                    )
                )
                results.append(result)
            complete = all(entry.status == "completed" for entry in results)
            status: LibraryDeletionStatus = "completed" if complete else "pending"
            return LibraryDeletionResult(status, tuple(results))
    except (OSError, ValueError, sqlite3.Error, LibraryError, LeaseBusy, _Blocked):
        return LibraryDeletionResult(
            "rejected", (LibraryRootDeletionResult(root, "rejected", "library_unavailable"),)
        )


def _library_root_result(root: Path, erase: Callable[[], bool]) -> LibraryRootDeletionResult:
    try:
        if erase():
            return LibraryRootDeletionResult(root, "completed")
    except (OSError, ValueError, sqlite3.Error, LibraryError, LeaseBusy, _Blocked):
        pass
    return LibraryRootDeletionResult(root, "pending", "cleanup_unverified")


def _check_target(
    source: Path, target: Path, installed: Path | None, moves: tuple[RetainedLibrary, ...]
) -> None:
    if (
        target.is_relative_to(source)
        or source.is_relative_to(target)
        or (installed is not None and target.is_relative_to(installed))
    ):
        raise _Blocked("Choose a separate library location outside the installation.")
    _check_retained_target(target, moves)
    if target.exists() and any(entry.name != ".env" for entry in target.iterdir()):
        raise _Blocked("The destination already contains files.")
    if not target.parent.is_dir():
        raise _Blocked("The destination parent is unavailable.")


def _check_retained_target(target: Path, moves: tuple[RetainedLibrary, ...]) -> None:
    identity = _directory_identity(target) if target.exists() else None
    for move in moves:
        predecessor = move.source
        if (
            target.is_relative_to(predecessor.path)
            or predecessor.path.is_relative_to(target)
            or identity == predecessor.directory_identity
        ):
            raise _Blocked("A superseded library cannot be used as a relocation target.")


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


def _verified_missing_portable_audio(
    memory: MemoryService, asset: AudioAsset, files: dict[str, str]
) -> bool:
    path = managed_path(memory.data_dir, asset.relative_path)
    if path.exists():
        return False
    receipt = memory._portable_receipt_for_asset(path, asset.meeting_id)
    if receipt is None or asdict(asset) not in receipt.snapshot["audio_assets"]:
        return False
    # The delete inventory already verified the completion and its full receipt set.
    completion_name = portable_completion_name(receipt.operation_id)
    return f"meetings/{asset.meeting_id}/states/{completion_name}" in files


def _source_inventory(
    memory: MemoryService,
    repo: MemoryRepository,
    sessions_roots: tuple[Path, ...],
    target: Path,
    moves: tuple[RetainedLibrary, ...],
) -> tuple[
    dict[str, str], dict[str, IngestSource], dict[str, RetainedMeeting], dict[str, NativeCustody]
]:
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

    meeting_fingerprints: dict[str, RetainedMeeting] = {}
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
        meeting_fingerprints[identity] = _meeting_fingerprints(repo, identity, registration)

    for row in repo.library.execute("SELECT * FROM audio_assets"):
        if files.get(row["relative_path"]) == row["sha256"]:
            continue
        asset = AudioAsset(**dict(row))
        if asset.status == "missing" and _verified_missing_portable_audio(memory, asset, files):
            continue
        raise _Blocked("Published audio lacks a verified managed copy.")

    for path in repo.library.managed_backup_paths():
        _record_file(source, files, path)

    # Move only well-formed settings belonging to a registered project. Include
    # their digests in the existing cutover inventory and revalidation.
    for path in _project_settings(repo):
        _record_file(source, files, path)

    for sessions in sessions_roots:
        _check_pending_sessions(sessions)

    aliases = _add_managed_sessions(source, repo, files, target)
    _check_unregistered_recovery(
        source / "sessions",
        {Path(relative): source / relative for relative in aliases},
        set(_suppressed_meeting_ids(repo.library, records)),
    )
    tombstones = {origin for record in records for origin in record.origins}
    if any((item.origin_path, item.origin_fingerprint) in tombstones for item in aliases.values()):
        raise _Blocked("A destination origin is suppressed by the deletion registry.")
    native_custody = {}
    previous = moves[-1] if moves else None
    predecessor = moves[-2] if len(moves) >= 2 else None
    for identity in meeting_fingerprints:
        relocated = _move_custody(previous, identity, destination=True, predecessor=predecessor)
        old = previous.meeting_fingerprints.get(identity) if previous is not None else None
        if old is not None and old.native_custody is not None and relocated is None:
            raise _Blocked("The recording custody chain for this move cannot be verified.")
        scope = memory._original_scope(repo, identity, relocated)
        if scope is None or scope.custody is None:
            if relocated is not None or (
                scope is not None and native_capture_noted(source, identity)
            ):
                raise _Blocked("The original recording has no verified producer custody.")
            continue
        custody = scope.custody
        if custody.relative not in aliases:
            raise _Blocked("A managed recording is missing from the move inventory.")
        alias = aliases[custody.relative]
        hashes = memory._original_hashes(repo, identity, custody)
        if (
            alias.meeting_id != identity
            or alias.origin_fingerprint != inventory_fingerprint(hashes)
            or any(
                files.get(f"{custody.relative}/{name}") != digest for name, digest in hashes.items()
            )
        ):
            raise _Blocked("A recording differs from its verified move inventory.")
        NativeDeletion.measure(source, custody, hashes)
        native_custody[identity] = custody
    return files, aliases, meeting_fingerprints, native_custody


def _check_pending_sessions(sessions: Path) -> None:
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


def _check_unregistered_recovery(
    sessions: Path, admitted: dict[Path, Path], suppressed: set[str]
) -> None:
    validate_session_directory(sessions)
    if not sessions.exists():
        return
    for directory in sessions.iterdir():
        if directory.name.startswith(".") or _is_redirect(directory.lstat()):
            continue
        if not directory.is_dir():
            continue
        registered = admitted.get(directory.relative_to(sessions.parent))
        if registered is not None and directory.samefile(registered):
            continue
        if not session_artifact_path(directory, "session.json").exists():
            continue
        try:
            metadata = read_session_metadata(directory)
        except (FileNotFoundError, ValueError, RuntimeError):
            # An unrecognized manifest does not establish a recoverable session.
            continue
        if metadata is None or metadata.status == "completed" or metadata.meeting_id in suppressed:
            continue
        try:
            recoverable = validate_recovery_audio(directory, metadata)
        except (OSError, RuntimeError):
            raise _Blocked("Native session audio could not be verified before moving.") from None
        except ValueError:
            continue
        if recoverable:
            raise _Blocked("An unregistered native session still needs local recovery.")


def _add_managed_sessions(
    source: Path, repo: MemoryRepository, files: dict[str, str], target: Path
) -> dict[str, IngestSource]:
    sessions = source / "sessions"
    aliases: dict[str, IngestSource] = {}
    origins = repo.library.execute(
        "SELECT DISTINCT origin_path FROM ingest_sources ORDER BY origin_path"
    )
    for (origin,) in origins:
        directory = Path(origin)
        if not directory.is_absolute() or not directory.is_relative_to(sessions):
            continue
        relative_session = directory.relative_to(sessions)
        if not relative_session.parts or relative_session.parts[0].startswith("."):
            continue
        relative = directory.relative_to(source).as_posix()
        directory = managed_path(source, relative, directory=True)
        if not directory.exists():
            continue  # Catalog provenance can outlive a removed native origin.
        marker = session_artifact_path(directory, "memory_pending.json")
        if marker.exists():
            raise _Blocked("A native session still needs publication recovery.")
        manifest = session_artifact_path(directory, "session.json")
        declared = SessionMetadata.model_validate_json(manifest.read_text(encoding="utf-8-sig"))
        opaque_legacy = declared.meeting_id is not None and not _is_uuid(declared.meeting_id)
        lineage = _legacy_retry_parent(repo.library, directory, ()) if opaque_legacy else None
        if opaque_legacy and lineage is None:
            raise _Blocked("An opaque native origin has no verified catalog lineage.")
        artifacts = read_retry_artifacts(directory) if opaque_legacy else read_artifacts(directory)
        registered = repo.get_ingest_source(origin, artifacts.fingerprint)
        if (
            artifacts.origin_path != origin
            or artifacts.metadata.meeting_id != declared.meeting_id
            or registered is None
            or not _is_uuid(registered.meeting_id)
            or repo.get_meeting(registered.meeting_id) is None
            or (
                _is_uuid(artifacts.metadata.meeting_id)
                and artifacts.metadata.meeting_id != registered.meeting_id
            )
            or (opaque_legacy and (lineage is None or lineage[0] != registered.meeting_id))
            or not _is_uuid(registered.revision_id)
        ):
            raise _Blocked("A managed native session could not be verified against its catalog.")
        assert registered.revision_id is not None
        revision = repo.get_revision(registered.revision_id)
        if revision is None or revision.meeting_id != registered.meeting_id:
            raise _Blocked("A managed native session has no verified publication revision.")
        destination = managed_path(target, relative, directory=True)
        aliases[relative] = IngestSource(
            registered.id,
            os.path.normcase(str(destination)),
            registered.origin_fingerprint,
            registered.meeting_id,
            registered.revision_id,
        )
        for name, digest in artifacts.files:
            _record_file(source, files, directory / name, digest)
    return aliases


def _install_aliases(repo: MemoryRepository, aliases: dict[str, IngestSource]) -> None:
    with repo.transaction():
        for alias in aliases.values():
            owners = repo.library.execute(
                "SELECT DISTINCT meeting_id FROM ingest_sources WHERE origin_path=?",
                (alias.origin_path,),
            )
            if any(owner[0] != alias.meeting_id for owner in owners):
                raise _Blocked("A destination native origin already belongs to another meeting.")
            existing = repo.get_ingest_source(alias.origin_path, alias.origin_fingerprint)
            if existing is not None:
                if existing.revision_id != alias.revision_id:
                    raise _Blocked("A destination native origin has conflicting revision lineage.")
                continue
            repo.insert_ingest_source(
                IngestSource(
                    str(uuid4()),
                    alias.origin_path,
                    alias.origin_fingerprint,
                    alias.meeting_id,
                    alias.revision_id,
                )
            )


def _sync_file(path: Path) -> None:
    # Windows requires a writable handle for FlushFileBuffers.
    with path.open("r+b") as stream:
        os.fsync(stream.fileno())


def _sync_directory(path: Path) -> None:
    if sys.platform != "win32":
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _verify_files(root: Path, files: dict[str, str]) -> None:
    for relative, digest in files.items():
        if file_hash(managed_path(root, relative)) != digest:
            raise _Blocked("Copied library files could not be verified.")


def _dotenv_identity(root: Path) -> tuple[int, int] | None:
    try:
        info = session_artifact_path(root, ".env").lstat()
        return info.st_dev, info.st_ino
    except FileNotFoundError:
        return None


def _verify_published(
    target: Path, files: dict[str, str], original_dotenv: tuple[int, int] | None
) -> None:
    entries: dict[Path, set[str]] = {target: set()}
    for relative in files:
        path = target / relative
        while path != target:
            entries.setdefault(path.parent, set()).add(path.name)
            path = path.parent
    if original_dotenv is not None:
        entries[target].add(".env")
    for directory, expected in entries.items():
        validate_session_directory(directory)
        if {entry.name for entry in directory.iterdir()} != expected:
            raise _Blocked("The destination contains unexpected entries.")
    if _dotenv_identity(target) != original_dotenv:
        raise _Blocked("The destination dotenv changed during relocation.")
    _verify_files(target, files)


def _backup(
    source: LibraryConnection,
    destination: Path,
    check_cancel: Callable[[], None],
    aliases: dict[str, IngestSource],
) -> None:
    def backup_progress(status: int, _remaining: int, _total: int) -> None:
        check_cancel()
        if status in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            raise _Blocked("The catalog could not be snapshotted while it was busy.")

    with closing(sqlite3.connect(destination, isolation_level=None)) as target:
        source.connection.backup(target, pages=128, progress=backup_progress)
        target.execute("PRAGMA journal_mode=DELETE")
        target.execute("PRAGMA foreign_keys=ON")
        target.row_factory = sqlite3.Row
        _install_aliases(MemoryRepository(LibraryConnection(target, destination.parent)), aliases)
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
    for relative_dir in sorted(directories, key=lambda path: (len(path.parts), path)):
        directory = target / relative_dir
        validate_session_directory(directory)
        if directory != target or not target.exists():
            directory.mkdir()
            identity = _directory_identity(directory)
            rollback.callback(_remove_installed_directory, directory, identity)

    for relative_file in files:
        destination = managed_path(target, relative_file)
        with destination.open("xb") as stream:
            info = os.fstat(stream.fileno())
        rollback.callback(_remove_installed_file, destination, (info.st_dev, info.st_ino))
        staged = managed_path(stage, relative_file)
        info = staged.lstat()
        os.replace(staged, destination)
        rollback.callback(_remove_installed_file, destination, (info.st_dev, info.st_ino))

    for relative_dir in sorted(directories, key=lambda path: -len(path.parts)):
        _sync_directory(target / relative_dir)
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
            if configuration.preferences.pending_relocated_deletions:
                raise _Blocked("A retained meeting deletion must settle before moving.")
            moves = configuration.preferences.retained_moves
            target = _destination_directory(destination.absolute())
            installed = (
                Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else None
            )
            _check_target(source, target, installed, moves)
            admission = self._admission
            if admission is None:
                raise _Blocked("Local library work could not be drained.")

            with admission(source, target), ExitStack() as owners:
                _check_target(source, _destination_directory(target), installed, moves)
                original_dotenv = _dotenv_identity(target)
                previous_env = _implicit_env_file(source, configuration.preferences).absolute()
                source_identity = _relocated_root(source)
                if moves and source_identity != moves[-1].destination:
                    raise _Blocked("The active library does not match its last verified move.")
                database = managed_path(source, "library.sqlite3")
                for suffix in ("-wal", "-shm", "-journal"):
                    session_artifact_path(source, database.name + suffix)
                connection = owners.enter_context(
                    closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True))
                )
                connection.row_factory = sqlite3.Row
                library = LibraryConnection(connection, source)
                suppression = owners.enter_context(catalog_read_view(library))
                _check_open_root(library, source_identity)
                try:
                    exports_pending = self._memory._recover_exports_locked() or _nonempty_directory(
                        source / ".exports"
                    )
                except (OSError, ValueError, LibraryError):
                    raise _Blocked(
                        "Pending exports must settle before moving the library."
                    ) from None
                if exports_pending:
                    raise _Blocked("Pending exports must settle before moving the library.")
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
                files, aliases, meeting_fingerprints, native_custody = _source_inventory(
                    self._memory, repo, sessions_roots, target, moves
                )
                backups, _ = verified_backups(library)
                notify(MigrationProgress("snapshot", total_files=len(files)))

                with TemporaryDirectory(prefix=".here-move-", dir=target.parent) as work:
                    stage = Path(work)
                    staged_database = stage / database.name
                    _backup(library, staged_database, check_cancel, aliases)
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
                    staged_backups = {}
                    for backup in backups:
                        backup_relative = backup.relative_to(source)
                        info = managed_path(stage, backup_relative.as_posix()).lstat()
                        staged_backups[backup_relative] = (info.st_dev, info.st_ino)
                    _check_target(source, _destination_directory(target), installed, moves)
                    with ExitStack() as rollback:
                        _publish(target, stage, result_files, rollback)
                        notify(MigrationProgress("activate", len(files), len(files)))
                        if (
                            _relocated_root(source) != source_identity
                            or _source_inventory(self._memory, repo, sessions_roots, target, moves)
                            != (files, aliases, meeting_fingerprints, native_custody)
                            or os.environ.get("HERE_DATA_DIR")
                        ):
                            raise _Blocked("The active library changed during the move.")
                        _verify_published(target, result_files, original_dotenv)
                        if verified_backups(library)[0] != backups:
                            raise _Blocked("Verified backups changed during the move.")
                        for backup, proof in backups.items():
                            backup_relative = backup.relative_to(source)
                            if files.get(backup_relative.as_posix()) != proof.digest:
                                raise _Blocked("Verified backup differs from the move snapshot.")
                            receipt, receipt_identity = attest_backup(
                                target,
                                target / backup_relative,
                                proof.digest,
                                created_identity=staged_backups[backup_relative],
                            )
                            rollback.callback(rollback_backup_receipt, receipt, receipt_identity)
                        _check_retained_target(target, moves)
                        for identity, custody in native_custody.items():
                            target_directory = custody.directory(target)
                            destination_identity = _directory_identity(target_directory)
                            meeting = meeting_fingerprints[identity]
                            meeting_fingerprints[identity] = RetainedMeeting(
                                inventory_digest=meeting.inventory_digest,
                                revisions_digest=meeting.revisions_digest,
                                origins_digest=meeting.origins_digest,
                                native_custody=(
                                    custody.relative,
                                    custody.identity,
                                    destination_identity,
                                ),
                            )
                        retained_library = RetainedLibrary(
                            source=source_identity,
                            destination=_relocated_root(target),
                            sessions_roots=sessions_roots,
                            meeting_fingerprints=meeting_fingerprints,
                        )
                        check_cancel()

                        def mark_activated() -> None:
                            nonlocal activated
                            activated = True
                            rollback.pop_all()

                        PreferencesService().activate_library(
                            target,
                            previous_env,
                            expected=configuration.preferences,
                            retained_library=retained_library,
                            before_replace=check_cancel,
                            on_commit=mark_activated,
                        )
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
