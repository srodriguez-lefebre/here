"""R88 application acceptance using an actual synthetic relocation."""

import json
from contextlib import closing
from pathlib import Path

import pytest
from fixtures.m5_settings_cases import DATA_ROOT_RELOCATION
from here.config import paths
from here.config.preferences import PreferencesConflict, PreferencesService, SettingsUnreadable
from here.memory import service as memory_service
from here.memory.database import LibraryError
from here.memory.service import MemoryService
from here.output.ownership import FileLease
from memory_fixtures import MEETING_ID, OTHER_MEETING_ID, make_session, write_json
from test_application_migration import _migrate
from test_application_migration import library as library
from test_memory_delete import _hidden, _rows


@pytest.fixture
def relocated_library(library, tmp_path, monkeypatch):
    source, fixed_file, project = library
    other_origin = make_session(
        source.data_dir / "sessions" / "other-synthetic-session",
        meeting_id=OTHER_MEETING_ID,
        transcript_text="An unrelated synthetic meeting.",
    )
    assert source.ingest_session(other_origin.directory).status == "inserted"
    dotenv = project / ".env"
    dotenv.write_bytes(b"OPENAI_API_KEY=synthetic-retained-source\n")
    monkeypatch.setattr("sys.frozen", False, raising=False)
    assert paths.get_env_file() == dotenv

    external = make_session(tmp_path / "external-session", meeting_id=MEETING_ID)
    destination = tmp_path / DATA_ROOT_RELOCATION["new_root"]
    assert _migrate(source, fixed_file, destination).status == "completed"
    assert paths.get_data_dir() == destination
    assert paths.get_env_file() == dotenv

    def selected(root: Path) -> MemoryService:
        return MemoryService(root, sessions_root=root / "sessions")

    retained, active = selected(source.data_dir), selected(destination)
    audio_paths = {}
    controls = {dotenv: dotenv.read_bytes()}
    controls.update({path: path.read_bytes() for path in external.directory.iterdir()})
    for memory in (retained, active):
        meeting = memory.get_meeting(MEETING_ID)
        other = memory.get_meeting(OTHER_MEETING_ID)
        assert meeting.segments and other.segments
        root = memory.data_dir
        audio_paths[root] = tuple(root / asset.relative_path for asset in meeting.audio_assets)
        assert audio_paths[root] and all(path.is_file() for path in audio_paths[root])
        controls.update(
            {
                root / asset.relative_path: (root / asset.relative_path).read_bytes()
                for asset in other.audio_assets
            }
        )
        assert _rows(root, "SELECT meeting_id FROM segments_fts WHERE meeting_id=?", (MEETING_ID,))
    return retained, active, audio_paths, controls


def _assert_cleaned(memory, audio_paths):
    root = memory.data_dir
    _hidden(memory)
    assert root.is_dir()
    assert memory.get_meeting(OTHER_MEETING_ID).segments
    assert _rows(root, "SELECT id FROM meetings WHERE id=?", (MEETING_ID,)) == []
    assert (
        _rows(root, "SELECT meeting_id FROM segments_fts WHERE meeting_id=?", (MEETING_ID,)) == []
    )
    assert all(not path.exists() for path in audio_paths[root])


def _assert_controls(controls):
    assert {path: path.read_bytes() for path in controls} == controls


def test_confirmed_delete_purges_both_verified_copies(relocated_library):
    retained, active, audio_paths, controls = relocated_library
    from here.application.migration import delete_relocated_meeting

    acknowledgements = []

    def release(meeting_id):
        assert meeting_id == MEETING_ID
        assert paths.get_data_dir() == active.data_dir
        with closing(FileLease(active.data_dir / ".memory.lock", timeout=0)):
            with closing(FileLease(retained.data_dir / ".memory.lock", timeout=0)):
                acknowledgements.append(meeting_id)

    active.before_delete.append(release)
    result = delete_relocated_meeting(active, MEETING_ID)

    assert result.meeting_id == MEETING_ID
    assert result.status == "completed"
    assert acknowledgements == [MEETING_ID]
    _assert_cleaned(active, audio_paths)
    _assert_cleaned(retained, audio_paths)
    _assert_controls(controls)
    assert paths.get_data_dir() == active.data_dir


def test_retained_cleanup_contention_is_pending_and_retryable_after_restart(relocated_library):
    retained, active, audio_paths, controls = relocated_library
    from here.application.migration import delete_relocated_meeting

    with closing(FileLease(retained.data_dir / ".memory.lock", timeout=0)):
        result = delete_relocated_meeting(active, MEETING_ID)
        assert result.meeting_id == MEETING_ID
        assert result.status == "pending"
        _hidden(active)
        assert all(path.is_file() for path in audio_paths[retained.data_dir])
        assert paths.get_data_dir() == active.data_dir

    root = paths.get_data_dir()
    assert root == active.data_dir
    restarted = MemoryService(root, sessions_root=root / "sessions")
    _hidden(restarted)
    _assert_controls(controls)
    result = delete_relocated_meeting(restarted, MEETING_ID)

    assert result.meeting_id == MEETING_ID
    assert result.status == "completed"
    _assert_cleaned(restarted, audio_paths)
    _assert_cleaned(retained, audio_paths)
    _assert_controls(controls)
    assert paths.get_data_dir() == active.data_dir


def test_unreadable_fixed_preferences_cannot_turn_r88_into_single_root_delete(
    relocated_library, monkeypatch
):
    retained, active, audio_paths, controls = relocated_library
    from here.application.migration import delete_relocated_meeting

    settings_file = paths.get_preferences_path()
    unreadable = b"{invalid synthetic settings"
    settings_file.write_bytes(unreadable)
    monkeypatch.setenv("HERE_DATA_DIR", str(active.data_dir))
    assert paths.get_data_dir() == active.data_dir

    try:
        result = delete_relocated_meeting(active, MEETING_ID)
    except (SettingsUnreadable, LibraryError):
        pass
    else:
        assert result.status == "rejected"

    assert settings_file.read_bytes() == unreadable
    for memory in (active, retained):
        assert memory.get_meeting(MEETING_ID).segments
        assert all(path.is_file() for path in audio_paths[memory.data_dir])
    _assert_controls(controls)


def test_rejected_active_ack_does_not_leave_a_pending_relocated_deletion(relocated_library):
    retained, active, audio_paths, controls = relocated_library
    from here.application.migration import delete_relocated_meeting

    def reject(meeting_id):
        assert meeting_id == MEETING_ID
        raise OSError("Synthetic playback release failed")

    active.before_delete.append(reject)
    result = delete_relocated_meeting(active, MEETING_ID)

    assert result.status == "rejected"
    for memory in (active, retained):
        assert memory.get_meeting(MEETING_ID).segments
        assert all(path.is_file() for path in audio_paths[memory.data_dir])
    _assert_controls(controls)
    assert MEETING_ID not in PreferencesService().load().pending_relocated_deletions


def test_retained_resume_requires_proof_beyond_minimal_tombstone(relocated_library, monkeypatch):
    retained, active, _, controls = relocated_library
    from here.application.migration import delete_relocated_meeting

    root = retained.data_dir
    marker = root / ".deletions" / f"{MEETING_ID}.json"
    attempted_records = []
    write_durable_json = memory_service.write_durable_json

    def stop_before_retained_barrier(path, document):
        if path == marker:
            attempted_records.append(document)
            raise OSError("Synthetic retained root barrier write failed")
        return write_durable_json(path, document)

    with monkeypatch.context() as patch:
        patch.setattr(memory_service, "write_durable_json", stop_before_retained_barrier)
        assert delete_relocated_meeting(active, MEETING_ID).status == "pending"

    _hidden(active)
    assert len(attempted_records) == 1
    assert not marker.exists()
    delete_query = "SELECT id FROM pending_operations WHERE kind='delete' AND meeting_id=?"
    assert _rows(root, delete_query, (MEETING_ID,)) == []

    previous_revision = retained.active_revision(MEETING_ID)
    assert previous_revision is not None
    text = "Independent publication after the interrupted cleanup."
    updated = make_session(
        root / "sessions" / "new-retained-revision",
        meeting_id=MEETING_ID,
        transcript_text=text,
        segments=[{"text": text, "start": 0.0, "end": 1.0}],
    )
    assert retained.ingest_session(updated.directory, revision_of=previous_revision).status == (
        "revised"
    )
    revision = retained.active_revision(MEETING_ID)
    assert revision is not None and revision != previous_revision
    publication = root / "meetings" / MEETING_ID / "revisions" / revision
    changed_files = {path: path.read_bytes() for path in publication.iterdir() if path.is_file()}
    assert changed_files

    # The original origin list matches the move, but no canonical retained
    # deletion journal ever attested to this newer publication.
    write_json(marker, attempted_records[0])
    restarted = MemoryService(active.data_dir, sessions_root=active.data_dir / "sessions")
    assert delete_relocated_meeting(restarted, MEETING_ID).status == "pending"

    assert _rows(root, delete_query, (MEETING_ID,)) == []
    assert {path: path.read_bytes() for path in changed_files} == changed_files
    _hidden(restarted)
    _assert_controls(controls)


def test_rejected_retry_clears_durable_intent_when_active_barrier_never_existed(
    relocated_library,
):
    retained, active, audio_paths, controls = relocated_library
    from here.application.migration import delete_relocated_meeting

    class Interrupted(BaseException):
        pass

    def interrupt(meeting_id):
        assert meeting_id == MEETING_ID
        assert MEETING_ID in PreferencesService().load().pending_relocated_deletions
        raise Interrupted

    active.before_delete.append(interrupt)
    with pytest.raises(Interrupted):
        delete_relocated_meeting(active, MEETING_ID)

    restarted = MemoryService(active.data_dir, sessions_root=active.data_dir / "sessions")
    assert MEETING_ID in PreferencesService().load().pending_relocated_deletions
    assert restarted.get_meeting(MEETING_ID).segments
    journal = "SELECT id FROM pending_operations WHERE kind='delete' AND meeting_id=?"
    assert _rows(restarted.data_dir, journal, (MEETING_ID,)) == []

    def reject(meeting_id):
        assert meeting_id == MEETING_ID
        raise OSError("Synthetic playback ACK failure on resumed attempt")

    restarted.before_delete.append(reject)
    result = delete_relocated_meeting(restarted, MEETING_ID)

    assert result.status == "rejected"
    assert MEETING_ID not in PreferencesService().load().pending_relocated_deletions
    for memory in (restarted, retained):
        assert memory.get_meeting(MEETING_ID).segments
        assert _rows(memory.data_dir, journal, (MEETING_ID,)) == []
        assert all(path.is_file() for path in audio_paths[memory.data_dir])
    _assert_controls(controls)


def test_root_selection_changed_by_release_ack_blocks_stale_deletion(relocated_library, tmp_path):
    retained, active, audio_paths, controls = relocated_library
    from here.application.migration import delete_relocated_meeting

    replacement = tmp_path / "independent-settings-root"
    replacement.mkdir()
    fixed_file = paths.get_preferences_path()
    edited_snapshots = []

    def switch(meeting_id):
        assert meeting_id == MEETING_ID
        assert paths.get_data_dir() == active.data_dir
        with closing(FileLease(active.data_dir / ".memory.lock", timeout=0)):
            with closing(FileLease(retained.data_dir / ".memory.lock", timeout=0)):
                # Simulate an external edit to the fixed settings file across
                # the ACK boundary, without moving or touching either library.
                preferences = json.loads(fixed_file.read_bytes())
                preferences["data_dir"] = str(replacement)
                write_json(fixed_file, preferences)
                edited_snapshots.append(fixed_file.read_bytes())

    active.before_delete.append(switch)
    try:
        result = delete_relocated_meeting(active, MEETING_ID)
    except (SettingsUnreadable, LibraryError):
        pass
    else:
        assert result.status != "completed"

    assert len(edited_snapshots) == 1
    with pytest.raises(SettingsUnreadable):
        paths.get_data_dir()
    assert fixed_file.read_bytes() == edited_snapshots[0]
    assert not list(replacement.iterdir())
    for memory in (active, retained):
        assert memory.get_meeting(MEETING_ID).segments
        assert all(path.is_file() for path in audio_paths[memory.data_dir])
    _assert_controls(controls)


@pytest.fixture
def twice_relocated_library(relocated_library, tmp_path):
    oldest, intermediate, audio_paths, controls = relocated_library
    dotenv = paths.get_env_file()
    destination = tmp_path / "third-managed-library"
    destination.mkdir()
    decoy = destination / ".env"
    decoy.write_bytes(b"OPENAI_API_KEY=synthetic-destination-decoy\n")

    result = _migrate(intermediate, paths.get_preferences_path(), destination)
    assert result.status == "completed", result
    assert paths.get_data_dir() == destination
    assert paths.get_env_file() == dotenv

    active = MemoryService(destination, sessions_root=destination / "sessions")
    selected = active.get_meeting(MEETING_ID)
    other = active.get_meeting(OTHER_MEETING_ID)
    assert selected.segments and other.segments
    audio_paths[destination] = tuple(
        destination / asset.relative_path for asset in selected.audio_assets
    )
    assert audio_paths[destination] and all(path.is_file() for path in audio_paths[destination])
    controls.update(
        {
            destination / asset.relative_path: (destination / asset.relative_path).read_bytes()
            for asset in other.audio_assets
        }
    )
    controls[decoy] = decoy.read_bytes()
    for sequence, memory in enumerate((oldest, intermediate, active)):
        root = memory.data_dir
        assert memory.get_meeting(MEETING_ID).segments
        assert _rows(root, "SELECT meeting_id FROM segments_fts WHERE meeting_id=?", (MEETING_ID,))
        sentinel = root / "unrelated-synthetic-file.txt"
        sentinel.write_text(f"Independent contents in library {sequence}", encoding="utf-8")
        controls[sentinel] = sentinel.read_bytes()

    return oldest, intermediate, active, audio_paths, controls


def test_r91_confirmed_delete_cleans_every_verified_library_in_the_chain(twice_relocated_library):
    oldest, intermediate, active, audio_paths, controls = twice_relocated_library
    from here.application.migration import delete_relocated_meeting

    result = delete_relocated_meeting(active, MEETING_ID)

    assert result.meeting_id == MEETING_ID
    assert result.status == "completed"
    for memory in (active, intermediate, oldest):
        _assert_cleaned(memory, audio_paths)
        publication = memory.data_dir / "meetings" / MEETING_ID
        assert not any(path.is_file() for path in publication.rglob("*"))
    assert paths.get_data_dir() == active.data_dir
    _assert_controls(controls)


def test_r91_unavailable_oldest_copy_stays_pending_until_verified_retry(twice_relocated_library):
    oldest, intermediate, active, audio_paths, controls = twice_relocated_library
    from here.application.migration import delete_relocated_meeting

    with closing(FileLease(oldest.data_dir / ".memory.lock", timeout=0)):
        result = delete_relocated_meeting(active, MEETING_ID)
        assert result.meeting_id == MEETING_ID
        assert result.status == "pending"
        _hidden(active)
        assert all(path.is_file() for path in audio_paths[oldest.data_dir])
        assert paths.get_data_dir() == active.data_dir
        _assert_controls(controls)

    assert oldest.get_meeting(MEETING_ID).segments
    root = paths.get_data_dir()
    restarted = MemoryService(root, sessions_root=root / "sessions")
    _hidden(restarted)
    result = delete_relocated_meeting(restarted, MEETING_ID)

    assert result.meeting_id == MEETING_ID
    assert result.status == "completed"
    for memory in (restarted, intermediate, oldest):
        _assert_cleaned(memory, audio_paths)
    assert paths.get_data_dir() == active.data_dir
    _assert_controls(controls)


@pytest.fixture
def pending_oldest_copy(twice_relocated_library):
    oldest, _, active, audio_paths, controls = twice_relocated_library
    from here.application.migration import delete_relocated_meeting

    with closing(FileLease(oldest.data_dir / ".memory.lock", timeout=0)):
        assert delete_relocated_meeting(active, MEETING_ID).status == "pending"

    assert PreferencesService().load().pending_relocated_deletions == (MEETING_ID,)
    assert paths.configuration_paths().data_dir == active.data_dir
    assert paths.get_data_dir() == active.data_dir
    _hidden(active)
    assert oldest.get_meeting(MEETING_ID).segments
    assert all(path.is_file() for path in audio_paths[oldest.data_dir])
    _assert_controls(controls)
    return oldest.data_dir


def _select_oldest_in_fixed_file(oldest):
    fixed_file = paths.get_preferences_path()
    serialized = json.loads(fixed_file.read_bytes())
    serialized["data_dir"] = str(oldest)
    write_json(fixed_file, serialized)
    return fixed_file, fixed_file.read_bytes()


@pytest.mark.parametrize(
    "read_selection",
    [lambda: paths.configuration_paths().data_dir, paths.get_data_dir],
    ids=["configuration_paths", "get_data_dir"],
)
def test_r91_bootstrap_refuses_implicitly_reactivated_pending_source(
    pending_oldest_copy, read_selection
):
    fixed_file, edited = _select_oldest_in_fixed_file(pending_oldest_copy)

    with pytest.raises(SettingsUnreadable):
        read_selection()

    assert fixed_file.read_bytes() == edited


def test_r91_preference_writer_refuses_to_reselect_pending_retained_source(pending_oldest_copy):
    fixed_file = paths.get_preferences_path()
    before = fixed_file.read_bytes()
    original_selection = paths.get_data_dir()

    with pytest.raises((PreferencesConflict, ValueError)):
        PreferencesService().update(data_dir=pending_oldest_copy)

    assert fixed_file.read_bytes() == before
    assert paths.get_data_dir() == original_selection


def test_r91_independent_explicit_root_survives_invalid_implicit_selection(
    pending_oldest_copy, tmp_path, monkeypatch
):
    fixed_file, edited = _select_oldest_in_fixed_file(pending_oldest_copy)
    independent = tmp_path / "operator-independent-root"
    independent.mkdir()
    monkeypatch.setenv("HERE_DATA_DIR", str(independent))

    assert paths.get_data_dir() == independent
    configuration = paths.configuration_paths()
    assert configuration.data_dir == independent
    assert configuration.preferences_error
    assert fixed_file.read_bytes() == edited
    assert not list(independent.iterdir())
