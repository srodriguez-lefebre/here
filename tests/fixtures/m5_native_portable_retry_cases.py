"""Inputs for an integrated A+B retry, portability and relocation test.

Import `native_portable_retry_cases` and the existing `recording` and
`library` fixtures into the consuming test module for pytest discovery.
The consumer uses the returned library and fixed settings anchor for the
active root, and the separate source library as the portable exporter input.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import pytest
from here.application import ApplicationState, HereApplicationController
from here.application.processing import SessionProcessor
from here.memory.models import Citation, MeetingDetail
from here.memory.native_originals import NativeDeletion
from here.memory.service import MemoryService
from here.output.session_writer import read_session_metadata
from memory_fixtures import (
    MEETING_ID,
    OTHER_MEETING_ID,
    SECOND_MARK,
    SyntheticSession,
    make_session,
)
from test_application_native_recording_deletion import FINAL_TEXT, ORIGINALS

PORTABLE_TEXT = "Synthetic indigo waypoint for portable playback."
PORTABLE_START_MS = 1000
PORTABLE_END_MS = 2000


@dataclass(frozen=True)
class NativePortableRetryCases:
    memory: MemoryService
    fixed_file: Path
    native: MeetingDetail
    native_relative_dir: Path
    native_originals: dict[Path, bytes]
    preserved_controls: dict[Path, bytes]
    portable_source: MemoryService
    portable_session: SyntheticSession
    portable_citation: Citation
    portable_sample_at_start: int


@pytest.fixture
def native_portable_retry_cases(recording, tmp_path: Path) -> NativePortableRetryCases:
    """Prepare a verified capture after a failed retry and an unrelated portable source."""
    memory, fixed_file, native_id, relative, controls = recording
    directory = memory.data_dir / relative
    originals = {
        relative / name: (directory / name).read_bytes() for name in (*ORIGINALS, "transcript.md")
    }
    assert all(originals.values())
    assert FINAL_TEXT.encode() in originals[relative / "transcript.txt"]
    before = memory.get_meeting(native_id)
    active_revision = memory.active_revision(native_id)
    assert active_revision is not None
    attempts: list[bool] = []

    def fail_transcription(*args, **kwargs):
        attempts.append(True)
        raise OSError("Synthetic failure on retry after completed capture")

    processor = SessionProcessor(
        transcribe=fail_transcription, retry_delays=(), memory_service=memory
    )
    controller = HereApplicationController(processor=processor, memory_service=memory)
    controller.retry(directory)
    terminal = controller.wait_until_terminal(20)
    assert terminal.worker_complete and terminal.state is ApplicationState.FAILED
    assert terminal.memory_warning is None and terminal.session_dir == directory
    assert len(attempts) == 1
    metadata = read_session_metadata(directory)
    assert metadata is not None and metadata.status == ApplicationState.FAILED.value

    native = memory.get_meeting(native_id)
    assert memory.active_revision(native_id) == active_revision
    assert native.revisions == before.revisions and native.segments == before.segments
    assert native.audio_assets == before.audio_assets
    assert native.revision_audio_assets == before.revision_audio_assets
    assert all(
        (memory.data_dir / path).read_bytes() == expected for path, expected in originals.items()
    )

    # Read the same committed native inventory the deletion owner will use.
    with memory._read_operation() as repo:
        scope = memory._original_scope(repo, native_id, None)
        assert scope is not None and scope.custody is not None
        assert scope.custody.directory(memory.data_dir) == directory
        inventory = memory._original_hashes(repo, native_id, scope.custody)
        measured = NativeDeletion.measure(memory.data_dir, scope.custody, inventory).hashes()
    assert all(
        measured[path.name] == sha256(expected).hexdigest() for path, expected in originals.items()
    )
    assert (
        inventory["session.json"] == sha256((directory / "session.json").read_bytes()).hexdigest()
    )

    assert len({native_id, MEETING_ID, OTHER_MEETING_ID}) == 3
    source_root = tmp_path / "portable-retry-source"
    sessions = source_root / "sessions"
    portable_session = make_session(
        sessions / "indigo-waypoint",
        meeting_id=OTHER_MEETING_ID,
        transcript_text=PORTABLE_TEXT,
        segments=[
            {
                "text": PORTABLE_TEXT,
                "start": PORTABLE_START_MS / 1000,
                "end": PORTABLE_END_MS / 1000,
            }
        ],
    )
    assert portable_session.audio_sha256 != sha256(originals[relative / "audio.wav"]).hexdigest()
    source = MemoryService(source_root, sessions_root=sessions)
    assert source.ingest_session(portable_session.directory).status == "inserted"
    portable = source.get_meeting(OTHER_MEETING_ID)
    (segment,) = portable.segments
    (asset,) = portable.audio_assets
    assert segment.text == PORTABLE_TEXT and PORTABLE_TEXT not in {
        native_segment.text for native_segment in native.segments
    }
    assert (segment.start_ms, segment.end_ms) == (PORTABLE_START_MS, PORTABLE_END_MS)
    assert segment.revision_id == portable.meeting.active_revision_id
    assert asset.sha256 == portable_session.audio_sha256
    return NativePortableRetryCases(
        memory=memory,
        fixed_file=fixed_file,
        native=native,
        native_relative_dir=relative,
        native_originals=originals,
        preserved_controls=controls,
        portable_source=source,
        portable_session=portable_session,
        portable_citation=Citation(OTHER_MEETING_ID, segment.revision_id, segment.id),
        portable_sample_at_start=SECOND_MARK,
    )
