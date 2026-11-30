"""R95 custody after recovery from an abruptly terminated native producer."""

import os
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path
from shutil import copytree

import numpy as np
import pytest
from fixtures.m5_settings_cases import DATA_ROOT_RELOCATION
from here.application.capture_lock import CaptureLock
from here.application.migration import delete_relocated_meeting
from here.application.processing import SessionProcessor
from here.application.recovery import RecoveryService
from here.memory.database import Busy, migrate, open_library
from here.memory.service import MemoryService, OwnershipBusy
from here.output.ownership import FileLease, LeaseBusy
from here.recording.journal import CaptureJournal
from here.transcription.client import TranscriptionResult
from here.transcription.segments import TranscriptSegment
from memory_fixtures import MEETING_ID, make_session

FINAL_TEXT = "Synthetic recovered native recording canary."
ORIGINALS = ("audio.wav", "transcript.txt", "raw_transcript.txt")


@pytest.fixture
def library(tmp_path):
    root = tmp_path / "data"
    with closing(open_library(root)) as database:
        migrate(database)
    make_session(root / "sessions" / DATA_ROOT_RELOCATION["session_origin"], meeting_id=MEETING_ID)
    return root



PRODUCER = """
import sys
import types
from pathlib import Path

import numpy as np

source, root, ready = (Path(value) for value in sys.argv[1:])
here = types.ModuleType("here")
here.__path__ = [str(source)]
sys.modules["here"] = here

from here.application.capture_lock import CaptureLock
from here.memory.database import Busy
from here.memory.service import MemoryService
from here.recording.journal import CaptureJournal

capture_lock = CaptureLock(root).acquire()
journal = CaptureJournal.create(root / "sessions", owned=True)
memory = MemoryService(root)
try:
    memory.begin_capture(journal.document.capture_id)
except Busy:
    # The controller continues the recording when catalog publication is busy.
    reservation = "busy"
else:
    reservation = "reserved"
writer = journal.open_writer(label="mic", sample_rate=8000, channels=1)
writer.write(np.full((800, 1), 1234, dtype=np.int16))
writer.checkpoint()
ready.write_text(f"{journal.document.capture_id} {reservation}\\n", encoding="utf-8")
sys.stdin.buffer.read(1)
"""


def _interrupt_producer(root, ready):
    environment = dict(os.environ)
    environment.pop("OPENAI_API_KEY", None)
    environment.pop("HERE_PROVIDER_SMOKE_KEY", None)
    environment["HERE_ENV_FILE"] = str(ready.parent / "absent.env")
    source = Path(__file__).resolve().parents[1] / "src"
    with subprocess.Popen(
        [sys.executable, "-c", PRODUCER, str(source), str(root), str(ready)],
        env=environment,
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as process:
        try:
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline and process.poll() is None:
                if ready.is_file():
                    signal = ready.read_text(encoding="utf-8")
                    if signal.endswith("\n"):
                        identity, reservation = signal.split()
                        return identity, reservation
                time.sleep(0.02)
            if process.poll() is not None:
                _, errors = process.communicate()
                pytest.fail(f"Synthetic producer exited before checkpoint: {errors!r}")
            pytest.fail("Synthetic producer did not publish its journal checkpoint")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)


def _complete_transcription(session, **kwargs):
    assert session.sources
    return TranscriptionResult(
        "Synthetic raw recovered transcript.",
        FINAL_TEXT,
        segments=[TranscriptSegment(FINAL_TEXT)],
    )


@pytest.mark.parametrize("busy", [True, False], ids=["catalog-busy", "catalog-reserved"])
def test_confirmed_deletion_removes_recovered_native_originals(library, tmp_path, busy):
    root = library
    sessions = root / "sessions"
    database = root / "library.sqlite3"
    with closing(sqlite3.connect(database)) as holder:
        if busy:
            holder.execute("BEGIN IMMEDIATE")
        identity, reservation = _interrupt_producer(root, tmp_path / "producer-ready")
        holder.rollback()

        row = holder.execute("SELECT status FROM meetings WHERE id=?", (identity,)).fetchone()
        reservation_row = holder.execute(
            "SELECT 1 FROM lifecycle_events WHERE meeting_id=?", (identity,)
        ).fetchone()
        assert (reservation, row, reservation_row) == (
            ("busy", None, None) if busy else ("reserved", ("recording",), (1,))
        )

    journal = CaptureJournal.load(sessions, identity)
    assert journal.document.state == "capturing"
    assert journal.recording_session().sources[0].frames == 800

    memory = MemoryService(root, sessions_root=sessions)
    recovery = RecoveryService(sessions, memory_service=memory)
    (candidate,) = [item for item in recovery.discover() if item.capture_id == identity]
    assert candidate.can_retry
    session_dir = recovery.materialize(candidate)
    assert session_dir == journal.destination

    processor = SessionProcessor(transcribe=_complete_transcription, memory_service=memory)
    assert processor.retry(session_dir).session_dir == session_dir
    _assert_confirmed_deletion(root, session_dir, identity, tmp_path)


def test_confirmed_deletion_removes_closed_originals_after_catalog_contention(library, tmp_path):
    root = library
    sessions = root / "sessions"
    memory = MemoryService(root, sessions_root=sessions)
    capture_lock = CaptureLock(root).acquire()
    try:
        journal = CaptureJournal.create(sessions, owned=True)
        identity = journal.document.capture_id
        try:
            with closing(sqlite3.connect(root / "library.sqlite3")) as holder:
                holder.execute("BEGIN IMMEDIATE")
                with pytest.raises(Busy) as contention:
                    memory.begin_capture(identity)
                assert not isinstance(contention.value, OwnershipBusy)
                holder.rollback()
                meeting = holder.execute("SELECT 1 FROM meetings WHERE id=?", (identity,))
                events = holder.execute(
                    "SELECT 1 FROM lifecycle_events WHERE meeting_id=?", (identity,)
                )
                assert meeting.fetchone() is None
                assert events.fetchone() is None

            writer = journal.open_writer(label="mic", sample_rate=8000, channels=1)
            try:
                writer.write(np.full((800, 1), 1234, dtype=np.int16))
            finally:
                writer.close()
            journal.finish()
            assert CaptureJournal.load(sessions, identity).document.state == "closed"
            memory.set_status(identity, "processing")
            with pytest.raises(OwnershipBusy):
                MemoryService.check_owner(root, identity)
            with pytest.raises(LeaseBusy):
                FileLease(CaptureJournal.owner_path(sessions, identity), timeout=0, create=False)

            processor = SessionProcessor(transcribe=_complete_transcription, memory_service=memory)
            artifacts = processor.process(
                journal.recording_session(), sessions, started_at=journal.document.started_at
            )
            assert artifacts.session_dir == journal.destination
        finally:
            try:
                memory.finish_capture(identity)
            finally:
                journal.release_ownership()
    finally:
        capture_lock.release()

    _assert_confirmed_deletion(root, artifacts.session_dir, identity, tmp_path)


def _assert_confirmed_deletion(root, session_dir, identity, tmp_path):
    sessions = root / "sessions"
    restarted = MemoryService(root, sessions_root=sessions)
    assert FINAL_TEXT in [segment.text for segment in restarted.get_meeting(identity).segments]

    external = tmp_path / "external" / session_dir.name
    copytree(session_dir, external)
    import_origin = sessions / DATA_ROOT_RELOCATION["session_origin"]
    controls = {
        directory / name: (directory / name).read_bytes()
        for directory in (external, import_origin)
        for name in ("audio.wav", "transcript.txt")
    }
    originals = [session_dir / name for name in ORIGINALS]
    assert all(path.read_bytes() for path in originals)

    deleted = delete_relocated_meeting(restarted, identity)

    assert {path: path.read_bytes() for path in controls} == controls
    retained = [path.name for path in originals if path.exists()]
    assert (deleted.status, deleted.pending_roots, retained) == ("completed", (), [])
