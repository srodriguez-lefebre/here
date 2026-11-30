"""R88 application acceptance using an actual synthetic relocation."""

from contextlib import closing
from pathlib import Path

import pytest
from fixtures.m5_settings_cases import DATA_ROOT_RELOCATION
from memory_fixtures import MEETING_ID, OTHER_MEETING_ID, make_session
from test_application_migration import _migrate, library as library
from test_memory_delete import _hidden, _rows

from here.config import paths
from here.memory.service import MemoryService
from here.output.ownership import FileLease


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
    assert _rows(root, "SELECT meeting_id FROM segments_fts WHERE meeting_id=?", (MEETING_ID,)) == []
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
