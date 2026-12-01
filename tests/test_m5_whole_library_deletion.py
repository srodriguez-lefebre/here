"""R93 application boundary against verified synthetic library ownership."""

import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest
from fixtures.m5_whole_library_delete_cases import (
    WholeLibraryDeleteCases,
    make_empty_legacy_delete_case,
    make_whole_library_delete_cases,
)
from here.application import migration
from here.application.composition import RootAdmission
from here.config.paths import configuration_paths
from here.memory.service import MemoryService, NotFound
from here.output.export_binding import _STREAM_ACCESS, _Windows
from memory_fixtures import MEETING_ID
from test_application_migration import library as library
from test_application_native_recording_deletion import (
    ORIGINALS,
)
from test_application_native_recording_deletion import (
    recording as recording,
)
from test_portability_export_recovery import _kill, _paused_export, _registration, _temporary


@pytest.fixture
def deletion_cases(tmp_path_factory, monkeypatch):
    return make_whole_library_delete_cases(tmp_path_factory.mktemp("r"), monkeypatch)


def _delete_library_data(memory):
    delete = getattr(migration, "delete_library_data", None)
    assert callable(delete), "The confirmed R93 application deletion boundary is absent"
    return delete(memory)


def _root_statuses(result):
    statuses = {entry.root: entry.status for entry in result.roots}
    assert len(statuses) == len(result.roots)
    return statuses


def _assert_purged(cases: WholeLibraryDeleteCases, root: Path):
    for path in (*cases.publications[root], cases.generated_backups[root]):
        assert not path.exists(), path

    catalog = root / "library.sqlite3"
    if not catalog.exists():
        return
    with closing(sqlite3.connect(f"{catalog.as_uri()}?mode=ro", uri=True)) as connection:
        assert (
            connection.execute(
                "SELECT id FROM meetings WHERE id IN (?, ?)", cases.meeting_ids
            ).fetchall()
            == []
        ), root
        assert (
            connection.execute(
                "SELECT id FROM participants WHERE id = ?", (cases.participant_id,)
            ).fetchall()
            == []
        ), root
        if connection.execute(
            "SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = 'segments_fts'"
        ).fetchone():
            assert (
                connection.execute(
                    "SELECT meeting_id FROM segments_fts WHERE meeting_id IN (?, ?)",
                    cases.meeting_ids,
                ).fetchall()
                == []
            ), root


def _assert_preserved(paths: dict[Path, bytes]):
    for path, content in paths.items():
        assert path.read_bytes() == content, path


def _restart(cases: WholeLibraryDeleteCases) -> MemoryService:
    paths = configuration_paths()
    assert (paths.data_dir, paths.env_file) == (cases.roots[-1], cases.retained_dotenv)
    return MemoryService(paths.data_dir, sessions_root=paths.data_dir / "sessions")


def _assert_catalog_empty(cases: WholeLibraryDeleteCases, memory: MemoryService):
    for identity in cases.meeting_ids:
        with pytest.raises(NotFound):
            memory.get_meeting(identity)
    assert memory.list_participants() == ()


def test_confirmed_delete_clears_all_verified_roots_and_preserves_foreign_data(deletion_cases):
    cases = deletion_cases
    participants = cases.memory.list_participants()
    assert cases.participant_id in {participant.id for participant in participants}
    for identity in cases.meeting_ids:
        assert cases.participant_id not in {
            participant.id for participant in cases.memory.list_participants(identity)
        }

    result = _delete_library_data(cases.memory)

    assert result.status == "completed"
    assert _root_statuses(result) == dict.fromkeys(cases.roots, "completed")
    for root in cases.roots:
        _assert_purged(cases, root)
    _assert_catalog_empty(cases, _restart(cases))
    _assert_preserved(cases.preserved)


def test_replaced_oldest_catalog_stays_pending_until_retry_with_real_custody(deletion_cases):
    cases = deletion_cases
    oldest, middle, active = cases.roots
    with cases.substitute_oldest_catalog() as replacement:
        uncertain_paths = (replacement, *cases.publications[oldest])
        uncertain_paths += (cases.generated_backups[oldest],)
        uncertain_bytes = {path: path.read_bytes() for path in uncertain_paths}

        first = _delete_library_data(cases.memory)

        assert first.status == "pending"
        assert _root_statuses(first) == {
            oldest: "pending",
            middle: "completed",
            active: "completed",
        }
        for root in (middle, active):
            _assert_purged(cases, root)
        _assert_preserved(uncertain_bytes)
        _assert_preserved(cases.preserved)

        restarted = _restart(cases)
        _assert_catalog_empty(cases, restarted)
        still_pending = _delete_library_data(restarted)

        assert still_pending.status == "pending"
        assert _root_statuses(still_pending)[oldest] == "pending"
        _assert_preserved(uncertain_bytes)

    result = _delete_library_data(_restart(cases))

    assert result.status == "completed"
    assert _root_statuses(result)[oldest] == "completed"
    for root in cases.roots:
        _assert_purged(cases, root)
    _assert_catalog_empty(cases, _restart(cases))
    _assert_preserved(cases.preserved)


def test_confirmed_delete_purges_verified_native_originals_and_preserves_clones(recording):
    memory, _, _, relative, controls = recording
    originals = tuple(memory.data_dir / relative / name for name in ORIGINALS)
    assert all(path.is_file() for path in originals)

    result = _delete_library_data(memory)

    assert result.status == "completed"
    assert _root_statuses(result) == {memory.data_dir: "completed"}
    assert all(not path.exists() for path in originals)
    _assert_preserved(controls)


def test_empty_library_erasure_preserves_foreign_backup_during_cold_reconcile(
    tmp_path_factory, monkeypatch
):
    memory, lookalike, original_bytes = make_empty_legacy_delete_case(
        tmp_path_factory.mktemp("r"), monkeypatch
    )

    result = _delete_library_data(memory)

    assert result.status == "completed", result
    assert _root_statuses(result) == {memory.data_dir: "completed"}
    assert lookalike.read_bytes() == original_bytes

    restarted = MemoryService(memory.data_dir, sessions_root=memory.data_dir / "sessions")
    restarted.reconcile()

    assert lookalike.read_bytes() == original_bytes
    catalog = memory.data_dir / "library.sqlite3"
    with closing(sqlite3.connect(f"{catalog.as_uri()}?mode=ro", uri=True)) as connection:
        assert connection.execute("SELECT id FROM meetings").fetchall() == []


@pytest.mark.skipif(sys.platform != "win32", reason="native Windows export ownership")
def test_cold_reconcile_preserves_external_export_temporary_after_whole_library_delete(
    deletion_cases,
):
    cases = deletion_cases
    active = cases.roots[-1]
    external = active.parent / "e"
    external.mkdir()
    destination = external / "out.here.zip"
    assert MEETING_ID in cases.meeting_ids
    with _paused_export(cases.memory, active / "sessions", destination) as process:
        registration = _registration(cases.memory)
        sibling = _temporary(destination)
        _kill(process)
    assert registration.is_file()
    assert not destination.exists()
    sibling_bytes = sibling.read_bytes()

    result = _delete_library_data(cases.memory)

    assert result.status == "completed"
    retired_on_completion = not registration.exists()
    assert sibling.read_bytes() == sibling_bytes
    assert not destination.exists()

    restarted = _restart(cases)
    restarted.reconcile()
    retired_after_reconcile = not registration.exists()

    assert sibling.read_bytes() == sibling_bytes
    assert not destination.exists()
    _assert_preserved(cases.preserved)
    _assert_catalog_empty(cases, restarted)

    target = active.parent / "d"
    moved = migration.MigrateDataRoot(restarted, admission=RootAdmission().relocation).run(target)

    assert sibling.read_bytes() == sibling_bytes
    assert not destination.exists()
    assert moved.status == "completed", moved
    assert configuration_paths().data_dir == target
    assert not (target / ".exports").exists()
    assert retired_on_completion, "R93 completed with the local registration still present"
    assert retired_after_reconcile, "Cold reconcile left the local registration present"
    assert not registration.exists()


@pytest.mark.skipif(sys.platform != "win32", reason="native Windows export ownership")
def test_whole_library_delete_retries_after_local_export_registration_unlocks(deletion_cases):
    cases = deletion_cases
    active = cases.roots[-1]
    external = active.parent / "e"
    external.mkdir()
    destination = external / "out.here.zip"
    with _paused_export(cases.memory, active / "sessions", destination) as process:
        registration = _registration(cases.memory)
        sibling = _temporary(destination)
        _kill(process)
    registration_bytes = registration.read_bytes()
    sibling_bytes = sibling.read_bytes()
    assert not destination.exists()

    windows = _Windows()
    volume = windows.volume_for(registration)
    with windows.hold_export_parent(registration.parent, volume, None) as parent:
        handle = windows.open_relative(parent, registration.name, access=_STREAM_ACCESS, share=0)
        try:
            result = _delete_library_data(cases.memory)
        finally:
            windows.close(handle)

    assert result.status == "pending", result
    assert _root_statuses(result)[active] == "pending"
    assert registration.read_bytes() == registration_bytes
    assert sibling.read_bytes() == sibling_bytes
    assert not destination.exists()

    retry = _delete_library_data(_restart(cases))

    assert retry.status == "completed", retry
    assert _root_statuses(retry) == dict.fromkeys(cases.roots, "completed")
    assert not registration.exists()
    assert sibling.read_bytes() == sibling_bytes
    assert not destination.exists()
