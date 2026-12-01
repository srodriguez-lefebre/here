import hashlib
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest
from fixtures.m5_portability_relocation_cases import (
    PendingPortableExport,
    make_pending_portable_export,
)
from fixtures.m5_relocation_destination_cases import make_existing_relocation_destination
from here.application import migration
from here.application.composition import RootAdmission
from here.config import paths
from here.config.preferences import PreferencesService
from here.memory import service
from here.memory.portability import PortabilityService
from here.memory.service import MemoryService, _ExportCleanupPending
from here.output.export_binding import ExportBindingError, _Windows
from here.output.ownership import FileLease
from memory_fixtures import MEETING_ID, make_session
from test_portability_export_recovery import _registration, _temporary

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="uses native portable export")


@pytest.fixture
def library(tmp_path, monkeypatch):
    for variable in ("HERE_DATA_DIR", "HERE_ENV_FILE", "OPENAI_API_KEY", "TRANSCRIPTIONS_DIR"):
        monkeypatch.delenv(variable, raising=False)
    for variable in ("LOCALAPPDATA", "XDG_DATA_HOME"):
        monkeypatch.setenv(variable, str(tmp_path / "per-user"))
    monkeypatch.setattr(paths, "PROJECT_ROOT", tmp_path / "development")
    monkeypatch.setattr(sys, "frozen", False, raising=False)

    source = tmp_path / "source"
    sessions = source / "sessions"
    session = make_session(sessions / "synthetic", meeting_id=MEETING_ID)
    PreferencesService().update(data_dir=source)
    memory = MemoryService(source, sessions_root=sessions)
    assert memory.ingest_session(session.directory).status == "inserted"
    return memory


def _move(memory, target, **options):
    return migration.MigrateDataRoot(memory, admission=RootAdmission().relocation).run(
        target, **options
    )


def _assert_archive_preserved(pending: PendingPortableExport) -> None:
    contents = pending.destination.read_bytes()
    assert len(contents) == pending.archive_bytes
    assert hashlib.sha256(contents).hexdigest() == pending.archive_sha256


def _abandon_export(memory: MemoryService, destination: Path, monkeypatch: pytest.MonkeyPatch):
    destination.parent.mkdir()
    cancel = False

    def cancel_after_write(written: int) -> None:
        nonlocal cancel
        cancel = written > 0

    def fail_disposition(windows, handle):
        raise ExportBindingError("Synthetic temporary cleanup failure")

    with monkeypatch.context() as failure:
        failure.setattr(_Windows, "dispose", fail_disposition)
        with pytest.raises(_ExportCleanupPending):
            PortabilityService(memory).export(
                (MEETING_ID,), destination, True, cancel_after_write, lambda: cancel
            )

    assert cancel
    registration = _registration(memory)
    sibling = _temporary(destination)
    assert sibling.stat().st_size > 0
    assert not destination.exists()
    return registration, sibling


@pytest.mark.parametrize("abandoned", [False, True], ids=["published", "abandoned"])
def test_move_retires_verified_export_registration_before_copy(
    library, tmp_path, monkeypatch, abandoned
):
    packages = tmp_path / "packages"
    if abandoned:
        destination = packages / "cancelled.here.zip"
        registration, sibling = _abandon_export(library, destination, monkeypatch)
        pending = None
    else:
        pending = make_pending_portable_export(library, packages, monkeypatch)
        destination = pending.destination
        registration = pending.registration
        sibling = None
    assert set(registration.parent.iterdir()) == {registration}
    sentinel = packages / "keep.txt"
    sentinel_bytes = b"Unrelated synthetic export neighbor"
    sentinel.write_bytes(sentinel_bytes)

    target = tmp_path / "target"
    locks = []
    connections = []
    events = []

    publication_lock = service._catalog_publication_lock
    recover = MemoryService._recover_exports_locked
    retain_owners = migration._retain_owners
    inventory = migration._source_inventory
    connect = sqlite3.connect

    def observe_lock(root):
        lock = publication_lock(root)
        if root == library.data_dir:
            locks.append(lock)
        return lock

    def observe_connection(*args, **kwargs):
        connection = connect(*args, **kwargs)
        connections.append(connection)
        return connection

    def observe_recovery(memory, **kwargs):
        events.append("recover")
        assert memory is library
        (lock,) = locks
        assert not lock.stream.closed
        before = tuple(connections)
        if sibling is not None:
            assert sibling.is_file()
        result = recover(memory, **kwargs)
        assert locks == [lock]
        assert not lock.stream.closed
        assert tuple(connections) == before
        assert not registration.exists()
        if sibling is not None:
            assert not sibling.exists()
        return result

    def observe_reservations(directory, leases):
        events.append("reserve")
        return retain_owners(directory, leases)

    def observe_inventory(*args, **kwargs):
        events.append("inventory")
        return inventory(*args, **kwargs)

    monkeypatch.setattr(service, "_catalog_publication_lock", observe_lock)
    monkeypatch.setattr(sqlite3, "connect", observe_connection)
    monkeypatch.setattr(MemoryService, "_recover_exports_locked", observe_recovery)
    monkeypatch.setattr(migration, "_retain_owners", observe_reservations)
    monkeypatch.setattr(migration, "_source_inventory", observe_inventory)

    result = _move(library, target, progress=lambda progress: events.append(progress.phase))

    assert result.status == "completed", result
    assert events.count("recover") == 1, events
    assert events.index("recover") < events.index("reserve") < events.index("inventory")
    assert events.index("inventory") < events.index("copy")
    assert paths.get_data_dir() == target
    assert not registration.exists()
    assert not (target / ".exports").exists()
    assert sentinel.read_bytes() == sentinel_bytes
    if pending is None:
        assert set(packages.iterdir()) == {sentinel}
    else:
        assert set(packages.iterdir()) == {destination, sentinel}
        _assert_archive_preserved(pending)


def test_move_blocks_when_source_export_registration_remains(library, tmp_path, monkeypatch):
    pending = make_pending_portable_export(library, tmp_path / "packages", monkeypatch)
    target = tmp_path / "target"
    preferences = paths.get_preferences_path()
    durable_files = (
        preferences,
        pending.registration,
        library.data_dir / "library.sqlite3",
        library.data_dir / library.get_meeting(MEETING_ID).audio_assets[0].relative_path,
    )
    before = tuple(path.read_bytes() for path in durable_files)
    owner = library.data_dir / ".owners" / f"{MEETING_ID}.lock"
    attempts = []
    phases = []
    recover = MemoryService._recover_exports_locked
    open_path = Path.open
    open_relative = _Windows.open_relative

    def contend_during_recovery(memory, **kwargs):
        # Hold the real meeting lease only during recovery so general move reservations
        # cannot accidentally supply the blocked result under test.
        with closing(FileLease(owner, timeout=0, create=False)):
            result = recover(memory, **kwargs)
            attempts.append(result)
            assert pending.registration.is_file()
            return result

    def observe_open(path, *args, **kwargs):
        assert path != pending.destination, "Relocation opened the final ZIP"
        return open_path(path, *args, **kwargs)

    def observe_relative(windows, parent, name, **kwargs):
        assert name != pending.destination.name, "Relocation opened the final ZIP by handle"
        return open_relative(windows, parent, name, **kwargs)

    with monkeypatch.context() as during_move:
        during_move.setattr(MemoryService, "_recover_exports_locked", contend_during_recovery)
        during_move.setattr(Path, "open", observe_open)
        during_move.setattr(_Windows, "open_relative", observe_relative)
        result = _move(library, target, progress=lambda progress: phases.append(progress.phase))

    assert result.status == "blocked", result
    assert len(attempts) == 1
    assert result.message
    for private_value in (tmp_path, pending.destination.name, pending.registration.name):
        assert str(private_value).casefold() not in result.message.casefold()
    assert phases == []
    assert not target.exists()
    assert paths.get_data_dir() == library.data_dir
    assert tuple(path.read_bytes() for path in durable_files) == before
    _assert_archive_preserved(pending)

    retry = _move(library, target)
    assert retry.status == "completed", retry
    assert paths.get_data_dir() == target
    assert not pending.registration.exists()
    _assert_archive_preserved(pending)


def test_move_leaves_occupied_destination_exports_untouched(library, tmp_path, monkeypatch):
    occupied = make_existing_relocation_destination(tmp_path)
    pending = make_pending_portable_export(library, tmp_path / "packages", monkeypatch)
    preferences = paths.get_preferences_path()
    before = preferences.read_bytes()
    registration_before = pending.registration.read_bytes()
    phases = []

    result = _move(
        library, occupied.destination, progress=lambda progress: phases.append(progress.phase)
    )

    assert result.status == "blocked", result
    assert phases == []
    inventory = {path.relative_to(occupied.destination) for path in occupied.destination.rglob("*")}
    assert inventory == set(occupied.inventory_before)
    assert occupied.preserved_file.read_bytes() == occupied.preserved_bytes
    assert paths.get_data_dir() == library.data_dir
    assert preferences.read_bytes() == before
    assert pending.registration.read_bytes() == registration_before
    _assert_archive_preserved(pending)
