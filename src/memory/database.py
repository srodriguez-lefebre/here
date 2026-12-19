"""Owned SQLite connections, transactional numbered migrations and managed backups."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import BinaryIO
from uuid import uuid4

from here.output.export_binding import _STREAM_ACCESS, _Windows
from here.output.paths import (
    _directory_identity,
    reserve_artifact_path,
    session_artifact_path,
    validate_session_directory,
)


class LibraryError(RuntimeError):
    """Recoverable local catalog failure; never implies loss of captured audio."""


class UnsupportedSchema(LibraryError):
    """The installed client cannot interpret a newer library schema."""


class IntegrityFailure(LibraryError):
    """A migration or catalog mutation violates the durable memory contract."""


class Busy(LibraryError):
    """Another worker holds the bounded catalog write lock."""


def storage_error(error: sqlite3.Error) -> LibraryError:
    if getattr(error, "sqlite_errorcode", 0) & 0xFF in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
        return Busy("Library is busy; retry the local operation")
    return IntegrityFailure(f"Library integrity operation failed ({type(error).__name__})")


@dataclass(frozen=True, slots=True)
class Migration:
    version: int
    name: str
    sql: str

    @property
    def checksum(self) -> str:
        return hashlib.sha256(self.sql.encode("utf-8")).hexdigest()


_INITIAL_SQL = """
CREATE TABLE schema_migrations (
    version INTEGER PRIMARY KEY, name TEXT NOT NULL, checksum TEXT NOT NULL
);
CREATE TABLE meetings (
    id TEXT PRIMARY KEY NOT NULL, legacy_session_id TEXT, title TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '', started_at TEXT, completed_at TEXT,
    duration_ms INTEGER CHECK (duration_ms >= 0), paused_ms INTEGER NOT NULL DEFAULT 0
        CHECK (paused_ms >= 0),
    status TEXT NOT NULL CHECK (status IN
        ('recording','processing','completed','failed','cancelled','interrupted','deleting')),
    active_revision_id TEXT, row_version INTEGER NOT NULL DEFAULT 1 CHECK (row_version > 0),
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
    FOREIGN KEY (id, active_revision_id) REFERENCES transcript_revisions(meeting_id, id)
);
CREATE INDEX meetings_legacy_id ON meetings(legacy_session_id);
CREATE TABLE audio_assets (
    id TEXT PRIMARY KEY NOT NULL,
    meeting_id TEXT NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
    relative_path TEXT NOT NULL UNIQUE, size_bytes INTEGER NOT NULL CHECK (size_bytes >= 0),
    sha256 TEXT NOT NULL CHECK (length(sha256) = 64), codec TEXT NOT NULL,
    sample_rate INTEGER NOT NULL CHECK (sample_rate > 0),
    channels INTEGER NOT NULL CHECK (channels > 0),
    duration_ms INTEGER NOT NULL CHECK (duration_ms >= 0),
    status TEXT NOT NULL CHECK (status IN ('available','missing','corrupt'))
);
CREATE TABLE transcript_revisions (
    id TEXT PRIMARY KEY NOT NULL,
    meeting_id TEXT NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
    revision_number INTEGER NOT NULL CHECK (revision_number > 0), raw_text TEXT NOT NULL,
    presentation_text TEXT, provider TEXT NOT NULL, model TEXT NOT NULL, created_at TEXT NOT NULL,
    origin TEXT NOT NULL, content_hash TEXT NOT NULL CHECK (length(content_hash) = 64),
    status TEXT NOT NULL CHECK (status IN ('complete','partial')),
    UNIQUE (meeting_id, revision_number), UNIQUE (meeting_id, id)
);
CREATE TABLE segments (
    id TEXT PRIMARY KEY NOT NULL,
    revision_id TEXT NOT NULL REFERENCES transcript_revisions(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL CHECK (ordinal >= 0), text TEXT NOT NULL,
    start_ms INTEGER CHECK (start_ms >= 0), end_ms INTEGER CHECK (end_ms >= 0),
    timing_source TEXT NOT NULL CHECK (timing_source IN ('provider','imported_explicit','absent')),
    speaker_key TEXT, UNIQUE (revision_id, ordinal), CHECK (end_ms >= start_ms),
    CHECK (timing_source != 'absent' OR (start_ms IS NULL AND end_ms IS NULL))
);
CREATE TABLE participants (id TEXT PRIMARY KEY NOT NULL, display_name TEXT NOT NULL);
CREATE TABLE meeting_participants (
    meeting_id TEXT NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
    participant_id TEXT NOT NULL REFERENCES participants(id), role TEXT,
    PRIMARY KEY (meeting_id, participant_id)
);
CREATE TABLE speaker_assignments (
    meeting_id TEXT NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
    revision_id TEXT NOT NULL, speaker_key TEXT NOT NULL,
    participant_id TEXT REFERENCES participants(id),
    PRIMARY KEY (meeting_id, revision_id, speaker_key),
    FOREIGN KEY (meeting_id, revision_id) REFERENCES transcript_revisions(meeting_id, id)
        ON DELETE CASCADE
);
CREATE TABLE lifecycle_events (
    id TEXT PRIMARY KEY NOT NULL,
    meeting_id TEXT NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
    kind TEXT NOT NULL, occurred_at TEXT NOT NULL,
    recorded_duration_ms INTEGER CHECK (recorded_duration_ms >= 0),
    payload TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE ingest_sources (
    id TEXT PRIMARY KEY NOT NULL, origin_path TEXT NOT NULL, origin_fingerprint TEXT NOT NULL,
    meeting_id TEXT NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
    revision_id TEXT, UNIQUE (origin_path, origin_fingerprint),
    FOREIGN KEY (meeting_id, revision_id) REFERENCES transcript_revisions(meeting_id, id)
);
CREATE TABLE pending_operations (
    id TEXT PRIMARY KEY NOT NULL, kind TEXT NOT NULL,
    phase TEXT NOT NULL CHECK (phase IN ('prepared','complete','reverted')),
    meeting_id TEXT, staging_path TEXT, destination_path TEXT,
    payload_json TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE deleted_origins (
    origin_fingerprint TEXT PRIMARY KEY NOT NULL, deleted_at TEXT NOT NULL
);
"""
_REVISION_AUDIO_SQL = """
CREATE UNIQUE INDEX audio_assets_meeting_id ON audio_assets(meeting_id, id);
CREATE TABLE revision_audio_assets (
    meeting_id TEXT NOT NULL, revision_id TEXT NOT NULL, asset_id TEXT NOT NULL,
    ordinal INTEGER NOT NULL CHECK (ordinal >= 0), source_file TEXT NOT NULL,
    PRIMARY KEY (revision_id, ordinal), UNIQUE (revision_id, source_file),
    FOREIGN KEY (meeting_id, revision_id) REFERENCES transcript_revisions(meeting_id, id)
        ON DELETE CASCADE,
    FOREIGN KEY (meeting_id, asset_id) REFERENCES audio_assets(meeting_id, id)
);
"""
MIGRATIONS = (
    Migration(1, "initial_catalog", _INITIAL_SQL),
    Migration(2, "revision_audio_assets", _REVISION_AUDIO_SQL),
    Migration(
        3,
        "grounded_answers",
        """
CREATE TABLE answers (
    id TEXT PRIMARY KEY NOT NULL, question TEXT NOT NULL,
    mode TEXT NOT NULL CHECK (mode IN ('local','provider')),
    provider TEXT, model TEXT, prompt_version TEXT NOT NULL, schema_version TEXT NOT NULL,
    scope_json TEXT NOT NULL CHECK (json_valid(scope_json)),
    coverage_json TEXT NOT NULL CHECK (json_valid(coverage_json)),
    source_inventory_json TEXT NOT NULL CHECK (
        json_valid(source_inventory_json) AND json_type(source_inventory_json)='array'
        AND json_array_length(source_inventory_json)>0
    ),
    status TEXT NOT NULL CHECK (status IN ('completed','cancelled','failed','historical')),
    message TEXT, created_at TEXT NOT NULL, cache_key TEXT NOT NULL,
    input_tokens INTEGER CHECK (input_tokens>=0),
    output_tokens INTEGER CHECK (output_tokens>=0),
    total_tokens INTEGER CHECK (total_tokens>=0),
    cached_input_tokens INTEGER CHECK (cached_input_tokens>=0),
    cost REAL CHECK (cost>=0)
);
CREATE INDEX answers_cache ON answers(cache_key) WHERE status='completed';
CREATE TABLE claims (
    id TEXT PRIMARY KEY NOT NULL, answer_id TEXT NOT NULL REFERENCES answers(id) ON DELETE CASCADE,
    kind TEXT NOT NULL CHECK (kind IN (
        'evidence','fact','synthesis','uncertainty','decision','task','blocker'
    )),
    text TEXT NOT NULL, owner_text TEXT, due_text TEXT,
    uncertainty INTEGER NOT NULL CHECK (uncertainty IN (0,1)),
    ordinal INTEGER NOT NULL CHECK (ordinal>=0), UNIQUE (answer_id, ordinal)
);
CREATE TABLE claim_citations (
    claim_id TEXT NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
    meeting_id TEXT NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
    revision_id TEXT NOT NULL REFERENCES transcript_revisions(id) ON DELETE CASCADE,
    segment_id TEXT NOT NULL REFERENCES segments(id) ON DELETE CASCADE,
    quote TEXT, start_char INTEGER, end_char INTEGER,
    ordinal INTEGER NOT NULL CHECK (ordinal>=0), PRIMARY KEY (claim_id, ordinal),
    FOREIGN KEY (meeting_id, revision_id) REFERENCES transcript_revisions(meeting_id, id)
);
CREATE INDEX claim_citations_meeting ON claim_citations(meeting_id);
""",
    ),
    Migration(
        4,
        "project_workspace",
        """
CREATE TABLE projects (
    id TEXT PRIMARY KEY NOT NULL, name TEXT NOT NULL UNIQUE COLLATE NOCASE,
    settings TEXT NOT NULL DEFAULT '{}', recent INTEGER NOT NULL DEFAULT 0
);
INSERT INTO projects(id,name) VALUES ('general','General');
CREATE TABLE project_meetings (
    meeting_id TEXT PRIMARY KEY NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
    project_id TEXT NOT NULL REFERENCES projects(id),
    metadata TEXT NOT NULL DEFAULT '{}', estimated_usd REAL NOT NULL DEFAULT 0
);
CREATE INDEX project_membership ON project_meetings(project_id);
""",
    ),
)
BUSY_TIMEOUT_MS = 250


@dataclass(frozen=True, slots=True)
class MigrationReport:
    from_version: int
    to_version: int
    applied_versions: tuple[int, ...] = ()
    backup_path: Path | None = None


@dataclass(slots=True)
class LibraryConnection:
    connection: sqlite3.Connection
    data_dir: Path
    storage_warning: str | None = None

    def execute(self, sql: str, parameters: tuple[object, ...] = ()) -> sqlite3.Cursor:
        """Translate bounded read locks as well as transaction write locks."""
        try:
            return self.connection.execute(sql, parameters)
        except sqlite3.Error as error:
            raise storage_error(error) from error

    def close(self) -> None:
        self.connection.close()

    def managed_backup_paths(self) -> tuple[Path, ...]:
        directory = self.data_dir / "backups"
        validate_session_directory(directory)
        if not directory.exists():
            return ()
        return tuple(
            session_artifact_path(directory, p.name)
            for p in sorted(directory.glob("library-*.sqlite3"))
        )


def _backup_identity(path: Path) -> tuple[int, int]:
    info = path.lstat()
    if not info.st_ino:
        raise LibraryError("Stable backup identity is unavailable")
    return info.st_dev, info.st_ino


def _backup_scope(root: Path) -> dict[str, object]:
    directory_identity = _directory_identity(root)
    if not directory_identity[1]:
        raise LibraryError("Stable backup root identity is unavailable")
    catalog = session_artifact_path(root, "library.sqlite3")
    return {
        "version": 1,
        "root": list(directory_identity),
        "catalog": list(_backup_identity(catalog)),
    }


def _backup_receipt(path: Path) -> Path:
    return session_artifact_path(path.parent, path.name + ".receipt.json")


def _stream_digest(stream: BinaryIO) -> str:
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def _backup_digest(path: Path, identity: tuple[int, int]) -> str:
    path = session_artifact_path(path.parent, path.name)
    with path.open("rb") as handle:
        before = os.fstat(handle.fileno())
        if (before.st_dev, before.st_ino) != identity or before.st_nlink != 1:
            raise LibraryError("Backup handle does not match its verified identity")
        digest = _stream_digest(handle)
        after = os.fstat(handle.fileno())
    path = session_artifact_path(path.parent, path.name)
    if (
        _backup_identity(path) != identity
        or before.st_size != after.st_size
        or before.st_mtime_ns != after.st_mtime_ns
    ):
        raise LibraryError("Backup changed during verification")
    return digest


@contextmanager
def _backup_directory(directory: Path) -> Iterator[tuple[_Windows, int, str]]:
    windows = _Windows()
    volume = windows.volume_for(directory)
    with windows.hold_directory(directory, volume) as ancestors:
        yield windows, ancestors[-1], volume


def _publish_backup_receipt(path: Path, document: dict[str, object]) -> tuple[int, int]:
    payload = json.dumps(document, separators=(",", ":")).encode()
    if os.name == "nt":
        with _backup_directory(path.parent) as (windows, parent, _volume):
            stage = f".backup-proof-{uuid4().hex}.stage"
            handle = windows.open_relative(
                parent, stage, access=_STREAM_ACCESS, share=0, create=True
            )
            installed = False
            try:
                with windows.stream(handle) as stream:
                    stream.write(payload)
                    stream.flush()
                    os.fsync(stream.fileno())
                    info = os.fstat(stream.fileno())
                windows.rename(handle, path.name, None)
                installed = True
            finally:
                try:
                    if not installed:
                        windows.dispose(handle)
                finally:
                    windows.close(handle)
        return info.st_dev, info.st_ino
    # Hard-link publication provides atomic no-replace semantics on non-Windows
    # development hosts. Removal of a verified backup requires native Windows I/O.
    stage_path = reserve_artifact_path(path, ".stage")
    try:
        with stage_path.open("wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
            info = os.fstat(stream.fileno())
        os.link(stage_path, path)
        return info.st_dev, info.st_ino
    finally:
        stage_path.unlink(missing_ok=True)


def attest_backup(
    root: Path,
    path: Path,
    digest: str | None = None,
    *,
    created_identity: tuple[int, int] | None = None,
) -> tuple[Path, tuple[int, int]]:
    verified_path = session_artifact_path(root / "backups", path.name)
    if path != verified_path:
        raise LibraryError("Backup path is outside its managed directory")
    identity = _backup_identity(path)
    if created_identity is not None and created_identity != identity:
        raise LibraryError("Backup changed before attestation")
    actual = _backup_digest(path, identity)
    if digest is not None and actual != digest:
        raise LibraryError("Backup changed before attestation")
    receipt = _backup_receipt(path)
    if receipt.exists():
        raise LibraryError("Backup receipt destination already exists")
    receipt_identity = _publish_backup_receipt(
        receipt, {**_backup_scope(root), "file": list(identity), "sha256": actual}
    )
    return receipt, receipt_identity


@dataclass(frozen=True, slots=True)
class VerifiedBackup:
    digest: str
    identity: tuple[int, int]
    receipt_identity: tuple[int, int]
    receipt_digest: str


def verified_backups(library: LibraryConnection) -> tuple[dict[Path, VerifiedBackup], bool]:
    """Discover receipts and prove scoped file identity plus content before use."""
    root = library.data_dir
    directory = root / "backups"
    validate_session_directory(directory)
    if not directory.exists():
        return {}, False
    verified: dict[Path, VerifiedBackup] = {}
    unresolved = False
    scope = _backup_scope(root)
    suffix = ".receipt.json"
    for entry in sorted(directory.glob("library-*.sqlite3.receipt.json")):
        try:
            receipt = session_artifact_path(directory, entry.name)
            receipt_identity = _backup_identity(receipt)
            with receipt.open("rb") as handle:
                info = os.fstat(handle.fileno())
                if (
                    (info.st_dev, info.st_ino) != receipt_identity
                    or info.st_nlink != 1
                    or info.st_size > 2048
                ):
                    raise ValueError("Unsafe backup receipt")
                payload = handle.read(2049)
            if len(payload) != info.st_size:
                raise ValueError("Backup receipt changed while being read")
            document = json.loads(payload)
            if (
                not isinstance(document, dict)
                or set(document) != {*scope, "file", "sha256"}
                or type(document["version"]) is not int
                or any(
                    not isinstance(document[key], list)
                    or len(document[key]) != 2
                    or any(type(part) is not int for part in document[key])
                    for key in ("root", "catalog", "file")
                )
                or not isinstance(document["sha256"], str)
                or re.fullmatch(r"[0-9a-f]{64}", document["sha256"]) is None
                or any(document[key] != value for key, value in scope.items())
            ):
                raise ValueError("Unknown backup receipt")
            backup = session_artifact_path(directory, receipt.name.removesuffix(suffix))
            if not backup.exists():
                # A normal selected deletion or an interrupted purge may already have
                # removed the backup. The sidecar has no user payload to recover.
                continue
            identity = _backup_identity(backup)
            digest = _backup_digest(backup, identity)
            if document["file"] != list(identity) or document["sha256"] != digest:
                raise ValueError("Backup is not the attested file")
            if (
                _backup_identity(backup) != identity
                or _backup_identity(receipt) != receipt_identity
            ):
                raise ValueError("Backup changed while being verified")
            verified[backup] = VerifiedBackup(
                digest, identity, receipt_identity, hashlib.sha256(payload).hexdigest()
            )
        except (OSError, ValueError, LibraryError, RecursionError):
            unresolved = True
    return verified, unresolved


@contextmanager
def _verified_backup_handle(
    windows: _Windows,
    parent: int,
    volume: str,
    name: str,
    identity: tuple[int, int],
    digest: str | None = None,
) -> Iterator[int]:
    handle = windows.open_relative(parent, name, access=_STREAM_ACCESS, share=0)
    try:
        windows.identity(handle, volume)
        with windows.stream(handle) as stream:
            info = os.fstat(stream.fileno())
            if (info.st_dev, info.st_ino) != identity:
                raise LibraryError("Verified backup identity changed before removal")
            if digest is not None and _stream_digest(stream) != digest:
                raise LibraryError("Verified backup changed before removal")
        yield handle
    finally:
        windows.close(handle)


def rollback_backup_receipt(path: Path, identity: tuple[int, int]) -> None:
    """Retire only the exact file installed by the current cutover."""
    if os.name != "nt" or not identity[1]:
        return
    with suppress(OSError, ValueError, LibraryError):
        with _backup_directory(path.parent) as (windows, parent, volume):
            with _verified_backup_handle(windows, parent, volume, path.name, identity) as handle:
                windows.dispose(handle)


def purge_verified_backups(library: LibraryConnection, *, meeting_id: str | None = None) -> bool:
    verified, unresolved = verified_backups(library)
    if not verified or os.name != "nt":
        return not (unresolved or verified)
    with _backup_directory(library.data_dir / "backups") as (windows, parent, volume):
        for path, proof in verified.items():
            try:
                if meeting_id is not None and not _backup_contains(path, meeting_id):
                    continue
                receipt = path.name + ".receipt.json"
                with _verified_backup_handle(
                    windows, parent, volume, receipt, proof.receipt_identity, proof.receipt_digest
                ) as receipt_handle:
                    with _verified_backup_handle(
                        windows, parent, volume, path.name, proof.identity, proof.digest
                    ) as backup_handle:
                        windows.dispose(backup_handle)
                    windows.verify_absent(
                        parent, path.name, message="Verified backup removal is not complete"
                    )
                    windows.dispose(receipt_handle)
                windows.verify_absent(
                    parent, receipt, message="Verified backup receipt removal is not complete"
                )
            except (OSError, ValueError, LibraryError, sqlite3.Error):
                unresolved = True
    return not unresolved


def _backup_contains(
    path: Path, meeting_id: str, *, legacy_origins: tuple[tuple[str, str], ...] | None = None
) -> bool:
    """Only pre-receipt snapshots need the Here ledger and an accepted origin as proof."""
    if legacy_origins is not None:
        with path.open("rb") as stream:
            if stream.read(16) != b"SQLite format 3\x00":
                return False
    # A managed snapshot is self-contained. Never follow, create or ignore live sidecars.
    for suffix in ("-wal", "-shm", "-journal"):
        if session_artifact_path(path.parent, path.name + suffix).exists():
            raise LibraryError("Backup has unresolved sidecars")
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as copy:
        copy.execute("PRAGMA trusted_schema=OFF")
        lookup = "SELECT 1 FROM meetings WHERE id=?"
        if legacy_origins is None:
            return copy.execute(lookup, (meeting_id,)).fetchone() is not None
        tables = copy.execute(
            "SELECT count(*) FROM sqlite_schema WHERE type='table' "
            "AND name IN ('schema_migrations','meetings','ingest_sources')"
        ).fetchone()[0]
        if tables != 3:
            return False
        version = _supported(copy)
        expected = [(m.version, m.name, m.checksum) for m in MIGRATIONS if m.version <= version]
        ledger = copy.execute(
            "SELECT version,name,checksum FROM schema_migrations ORDER BY version"
        ).fetchall()
        if not expected or ledger != expected:
            raise LibraryError("Unrecognized backup migration ledger")
        if not copy.execute(lookup, (meeting_id,)).fetchone():
            return False
        matches = copy.execute(
            "SELECT origin_path,origin_fingerprint FROM ingest_sources WHERE meeting_id=?",
            (meeting_id,),
        )
        if not set(legacy_origins).intersection(matches):
            raise LibraryError("Cannot verify the meeting origin in the backup")
        _check(copy)
        return True


def purge_meeting_backups(
    library: LibraryConnection, meeting_id: str, origins: tuple[tuple[str, str], ...]
) -> None:
    """Never downgrade an invalid receipt to the legacy deletion authority."""
    legacy = [path for path in library.managed_backup_paths() if not _backup_receipt(path).exists()]
    if not purge_verified_backups(library, meeting_id=meeting_id):
        raise LibraryError("Verified backup cleanup remains pending")
    for path in legacy:
        identity = _backup_identity(path)
        digest = _backup_digest(path, identity)
        try:
            if not _backup_contains(path, meeting_id, legacy_origins=origins):
                continue
        except sqlite3.Error as error:
            raise storage_error(error) from error
        if _backup_receipt(path).exists() or _backup_digest(path, identity) != digest:
            raise LibraryError("Legacy backup changed during verification")
        path.unlink()


def _version(connection: sqlite3.Connection) -> int:
    return int(connection.execute("PRAGMA user_version").fetchone()[0])


def _supported(connection: sqlite3.Connection) -> int:
    version = _version(connection)
    if version > MIGRATIONS[-1].version:
        raise UnsupportedSchema(f"Library schema {version} requires a newer here client")
    return version


def open_library(data_dir: Path) -> LibraryConnection:
    directory = Path(data_dir).absolute()
    validate_session_directory(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = session_artifact_path(directory, "library.sqlite3")
    # SQLite may access its sidecars before our first PRAGMA; validate them too.
    for suffix in ("-wal", "-shm", "-journal"):
        session_artifact_path(directory, path.name + suffix)
    try:
        connection = sqlite3.connect(path, timeout=BUSY_TIMEOUT_MS / 1000, isolation_level=None)
    except sqlite3.Error as error:
        raise storage_error(error) from error
    try:
        _supported(connection)  # Refuse future schemas before changing persistent pragmas.
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
        # WAL's shared memory is local-host only; UNC roots use rollback journaling.
        remote = str(directory).startswith(("\\\\", "//"))
        if os.name == "nt":
            import ctypes

            drive_type = ctypes.windll.kernel32.GetDriveTypeW(str(directory.anchor))
            # Only proven fixed/removable/RAM volumes can use local WAL semantics.
            remote = remote or drive_type not in (2, 3, 6)
        mode = "DELETE" if remote else "WAL"
        connection.execute(f"PRAGMA journal_mode={mode}")
        connection.execute("PRAGMA synchronous=FULL")
        connection.row_factory = sqlite3.Row
        warning = (
            (
                "Biblioteca en volumen remoto; se usa journal local de reversión, "
                "con menor concurrencia"
            )
            if remote
            else None
        )
        return LibraryConnection(connection, directory, warning)
    except sqlite3.Error as error:
        connection.close()
        raise storage_error(error) from error
    except BaseException:
        connection.close()
        raise


def _check(connection: sqlite3.Connection) -> None:
    if connection.execute("PRAGMA foreign_key_check").fetchall():
        raise IntegrityFailure("Library foreign key check failed")
    if [row[0] for row in connection.execute("PRAGMA integrity_check")] != ["ok"]:
        raise IntegrityFailure("Library integrity check failed")


def _backup(library: LibraryConnection, version: int) -> Path:
    directory = library.data_dir / "backups"
    validate_session_directory(directory)
    directory.mkdir(exist_ok=True)
    path: Path = session_artifact_path(directory, f"library-v{version}-{uuid4().hex}.sqlite3")
    source_path = session_artifact_path(library.data_dir, "library.sqlite3")
    # A separate read connection snapshots committed WAL under the migrator's write lock.
    # Backing up the connection holding BEGIN IMMEDIATE would wait on itself.
    deadline = monotonic() + BUSY_TIMEOUT_MS / 1000

    def progress(status: int, remaining: int, total: int) -> None:
        if status in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED) and monotonic() > deadline:
            raise Busy("Library backup is busy; retry migration")

    created_identity = None
    try:
        # The original handle pins the Windows directory entry against a rename
        # for the lifetime of SQLite's path-based backup and receipt publication.
        with path.open("x+b") as reserved:
            info = os.fstat(reserved.fileno())
            created_identity = (info.st_dev, info.st_ino)
            with closing(sqlite3.connect(source_path, isolation_level=None)) as source:
                with closing(sqlite3.connect(path, isolation_level=None)) as destination:
                    source.backup(destination, pages=128, progress=progress, sleep=0.01)
                    _check(destination)
            # Preserve a usable legacy backup even when its filesystem cannot
            # supply a future R93 ownership proof.
            with suppress(OSError, ValueError, LibraryError):
                if created_identity[1]:
                    attest_backup(library.data_dir, path, created_identity=created_identity)
    except BaseException:
        if os.name == "nt" and created_identity is not None and created_identity[1]:
            with (
                suppress(OSError, ValueError, LibraryError),
                _backup_directory(directory) as (windows, parent, volume),
                _verified_backup_handle(
                    windows, parent, volume, path.name, created_identity
                ) as handle,
            ):
                windows.dispose(handle)
        raise
    return path


def _statements(sql: str):
    statement = ""
    for character in sql:
        statement += character
        if character == ";" and sqlite3.complete_statement(statement):
            yield statement
            statement = ""
    if statement.strip():
        yield statement


def migrate(library: LibraryConnection) -> MigrationReport:
    connection = library.connection
    if connection.in_transaction:
        raise IntegrityFailure("Migration requires its own transaction")
    backup_path = None
    try:
        _supported(connection)
        connection.execute("BEGIN IMMEDIATE")
        version = _supported(connection)
        existing = connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='schema_migrations'"
        ).fetchone()
        if existing:
            applied = {
                row[0]: (row[1], row[2])
                for row in connection.execute(
                    "SELECT version, name, checksum FROM schema_migrations"
                )
            }
            expected = {m.version: (m.name, m.checksum) for m in MIGRATIONS if m.version <= version}
            if applied != expected:
                raise IntegrityFailure("Migration ledger checksum or version mismatch")
        elif version:
            raise IntegrityFailure("Missing library migration ledger")
        pending = tuple(m for m in MIGRATIONS if m.version > version)
        if pending:
            has_tables = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' LIMIT 1"
            ).fetchone()
            if has_tables:
                backup_path = _backup(library, version)
            for migration in pending:
                if migration.version != _version(connection) + 1:
                    raise IntegrityFailure("Library migrations must be contiguous")
                for statement in _statements(migration.sql):
                    connection.execute(statement)
                connection.execute(
                    "INSERT INTO schema_migrations VALUES (?, ?, ?)",
                    (migration.version, migration.name, migration.checksum),
                )
                connection.execute(f"PRAGMA user_version={migration.version}")
        _check(connection)
        connection.commit()
        return MigrationReport(
            version, _version(connection), tuple(m.version for m in pending), backup_path
        )
    except sqlite3.Error as error:
        connection.rollback()
        raise storage_error(error) from error
    except BaseException:
        connection.rollback()
        raise
