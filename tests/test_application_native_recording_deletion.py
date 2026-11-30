"""R95 confirmed deletion with the real capture, publication and migration owners."""

import json
from contextlib import closing
from pathlib import Path
from shutil import copytree
from threading import Event

import pytest
from here.application import ApplicationState, HereApplicationController, StartRequest
from here.application.migration import delete_relocated_meeting
from here.application.models import SourceMode
from here.application.processing import SessionProcessor
from here.application.recovery import RecoveryService
from here.config import paths
from here.memory.database import open_library
from here.memory.service import MemoryService
from here.recording.isolated import WindowsRecordingHandle
from here.transcription.client import TranscriptionResult
from here.transcription.segments import TranscriptSegment
from here.ui.contract import ApplicationUiAdapter
from memory_fixtures import MEETING_ID
from test_application_controller import FakeLive, wait_for_state
from test_application_migration import _migrate
from test_application_migration import library as library
from test_memory_capture_ownership import _real_child_factory
from test_memory_delete import _hidden, _lose_database

ORIGINALS = ("audio.wav", "transcript.txt", "raw_transcript.txt")
FINAL_TEXT = "Synthetic R95 recording canary."


class SyntheticLive(FakeLive):
    def submit_block(self, *args):
        # The real capture still writes PCM and journal checkpoints.
        pass

    def complete(self):
        return TranscriptionResult(
            "Synthetic raw R95 recording canary.",
            FINAL_TEXT,
            segments=[TranscriptSegment(FINAL_TEXT)],
        )


@pytest.fixture
def recording(library, tmp_path, monkeypatch):
    memory, fixed_file, _ = library
    sessions = memory.data_dir / "sessions"
    launch, helpers = _real_child_factory(tmp_path, "normal")
    has_audio = Event()
    identities = []

    def forbidden(*args, **kwargs):
        pytest.fail("This test only permits synthetic audio and transcription")

    monkeypatch.setattr("socket.socket.connect", forbidden)
    monkeypatch.setattr("here.transcription.client.build_client", forbidden)

    def capture(request, sink):
        def observe(*args):
            sink(*args)
            has_audio.set()

        handle = WindowsRecordingHandle(
            request.source_mode.value,
            sessions_root=request.output_dir,
            helper_factory=launch,
            block_sink=observe,
        )
        identities.append(handle.meeting_id)
        return handle

    controller = HereApplicationController(
        capture_factory=capture,
        live_factory=lambda *args: SyntheticLive(),
        processor=SessionProcessor(transcribe=forbidden, memory_service=memory),
        memory_service=memory,
    )
    controller.start(StartRequest(sessions, source_mode=SourceMode.MICROPHONE))
    try:
        wait_for_state(controller, ApplicationState.RECORDING, timeout=15)
        assert has_audio.wait(10), "Synthetic microphone produced no PCM"
    finally:
        if controller.snapshot.state in (ApplicationState.PREPARING, ApplicationState.RECORDING):
            controller.stop()
        terminal = controller.wait_until_terminal(20)
    assert terminal.worker_complete and terminal.state is ApplicationState.COMPLETED
    assert terminal.memory_warning is None
    assert terminal.session_dir is not None and terminal.session_dir.parent == sessions
    assert len(helpers) == 1 and helpers[0].process.poll() == 0
    (identity,) = identities
    meeting = memory.get_meeting(identity)
    assert meeting.audio_assets
    assert FINAL_TEXT in [segment.text for segment in meeting.segments]
    relative = terminal.session_dir.relative_to(memory.data_dir)

    # Cloned bytes with the same native-looking name and UUID confer no ownership.
    external = tmp_path / "external" / terminal.session_dir.name
    foreign = sessions / "foreign" / terminal.session_dir.name
    for copy in (external, foreign):
        copytree(terminal.session_dir, copy)
    dotenv = memory.data_dir / ".env"
    dotenv.write_bytes(b"OPENAI_API_KEY=synthetic-r95-dotenv\n")
    controls = {dotenv: dotenv.read_bytes()}
    for copy in (external, foreign):
        controls.update({path: path.read_bytes() for path in copy.iterdir() if path.is_file()})
    return memory, fixed_file, identity, relative, controls


def _originals(root, relative):
    return tuple(root / relative / name for name in ORIGINALS)


def _restart(root):
    return MemoryService(root, sessions_root=root / "sessions")


def _move(memory, fixed_file, root):
    moved = _migrate(memory, fixed_file, root)
    assert moved.status == "completed", moved
    assert paths.get_data_dir() == root
    return _restart(root)


def _chain(recording, tmp_path, hops):
    memory, fixed_file, identity, relative, controls = recording
    roots = [memory.data_dir]
    for index in range(hops):
        memory = _move(memory, fixed_file, tmp_path / f"library-copy-{index + 1}")
        roots.append(memory.data_dir)
    for root in roots:
        assert all(path.read_bytes() for path in _originals(root, relative))
        assert _restart(root).get_meeting(identity).audio_assets
    return _restart(roots[-1]), roots


def _assert_removed(root, relative):
    retained = [path.name for path in _originals(root, relative) if path.exists()]
    assert retained == [], f"Here-created originals remain in {root.name}: {retained}"


def _assert_restarted(memory, identity, relative):
    _hidden(memory, identity)
    recovery = RecoveryService(memory.data_dir / "sessions", memory_service=memory)
    assert memory.data_dir / relative not in {item.session_dir for item in recovery.discover()}
    with closing(open_library(memory.data_dir)) as library:
        assert library.execute("PRAGMA integrity_check").fetchall()[0][0] == "ok"
        assert library.execute("PRAGMA foreign_key_check").fetchall() == []


@pytest.mark.parametrize("hops", [0, 2], ids=["active-only", "A-B-C"])
def test_confirmed_deletion_purges_owned_originals_across_verified_roots(recording, tmp_path, hops):
    _, fixed_file, identity, relative, controls = recording
    active, roots = _chain(recording, tmp_path, hops)

    acknowledgements = []
    active.before_delete.append(acknowledgements.append)
    deleted = delete_relocated_meeting(active, identity)
    assert deleted.status == "completed", deleted
    assert acknowledgements == [identity]
    for root in roots:
        restarted = _restart(root)
        _hidden(restarted, identity)
        assert restarted.get_meeting(MEETING_ID).audio_assets
    assert {path: path.read_bytes() for path in controls} == controls

    for root in roots:
        _assert_removed(root, relative)
        _assert_restarted(_restart(root), identity, relative)

    later = _move(active, fixed_file, tmp_path / "library-after-cleanup")
    _assert_restarted(later, identity, relative)
    _assert_removed(later.data_dir, relative)
    assert later.get_meeting(MEETING_ID).audio_assets
    assert {path: path.read_bytes() for path in controls} == controls


@pytest.mark.parametrize("damaged_index", [0, 2], ids=["retained-A", "active-C"])
def test_unverified_originals_identify_pending_copy_until_safe_retry(
    recording, tmp_path, damaged_index
):
    _, fixed_file, identity, relative, controls = recording
    active, roots = _chain(recording, tmp_path, 2)
    damaged_root = roots[damaged_index]
    audio, transcript, raw = _originals(damaged_root, relative)
    original = transcript.read_bytes()
    changed = {audio: audio.read_bytes(), raw: raw.read_bytes()}
    # An in-place edit keeps the file identity while invalidating the publication hash.
    changed[transcript] = original + b"\nIndependent synthetic edit.\n"
    transcript.write_bytes(changed[transcript])

    pending = delete_relocated_meeting(active, identity)
    assert pending.status == "pending", "An unverified native copy was reported as cleaned"
    assert pending.pending_roots == (damaged_root,)
    assert {path: path.read_bytes() for path in changed} == changed
    restarted = _restart(active.data_dir)
    restarted.reconcile()
    _assert_restarted(restarted, identity, relative)
    assert {path: path.read_bytes() for path in changed} == changed
    if damaged_index == 0:
        for root in roots[1:]:
            _assert_removed(root, relative)

    transcript.write_bytes(original)
    retried = delete_relocated_meeting(restarted, identity)
    assert retried.status == "completed", retried
    assert retried.pending_roots == ()
    for root in roots:
        _assert_removed(root, relative)
        _assert_restarted(_restart(root), identity, relative)
    later = _move(restarted, fixed_file, tmp_path / "library-after-retry")
    _assert_restarted(later, identity, relative)
    assert {path: path.read_bytes() for path in controls} == controls


def test_byte_identical_directory_replacement_needs_verified_custody(recording, tmp_path):
    _, _, identity, relative, controls = recording
    active, roots = _chain(recording, tmp_path, 2)
    replaced = roots[1] / relative
    genuine = tmp_path / "retained-original"
    replaced.rename(genuine)
    copytree(genuine, replaced)
    snapshot = {path.name: path.read_bytes() for path in replaced.iterdir()}

    pending = delete_relocated_meeting(active, identity)
    assert pending.status == "pending"
    assert pending.pending_roots == (roots[1],)
    assert {path.name: path.read_bytes() for path in replaced.iterdir()} == snapshot

    foreign = tmp_path / "replacement-control"
    replaced.rename(foreign)
    genuine.rename(replaced)
    restarted = _restart(active.data_dir)
    retried = delete_relocated_meeting(restarted, identity)
    assert retried.status == "completed", retried
    for root in roots:
        _assert_removed(root, relative)
    assert {path.name: path.read_bytes() for path in foreign.iterdir()} == snapshot
    assert {path: path.read_bytes() for path in controls} == controls


def test_r42_barrier_stays_minimal_and_native_cleanup_replays_after_crash(
    recording, monkeypatch
):
    memory, _, identity, relative, controls = recording
    root = memory.data_dir

    class SimulatedProcessDeath(BaseException):
        pass

    def stop_after_barrier(*args):
        raise SimulatedProcessDeath()

    with monkeypatch.context() as patch:
        patch.setattr(MemoryService, "_prepare_delete", stop_after_barrier)
        with pytest.raises(SimulatedProcessDeath):
            delete_relocated_meeting(memory, identity)

    record = json.loads((root / ".deletions" / f"{identity}.json").read_bytes())
    assert record.keys() == {"schema_version", "meeting_id", "origins", "phase"}
    assert (record["schema_version"], record["meeting_id"], record["phase"]) == (
        1,
        identity,
        "pending",
    )
    restarted = _restart(root)
    _hidden(restarted, identity)
    assert all(path.read_bytes() for path in _originals(root, relative))

    settings = ApplicationUiAdapter(
        HereApplicationController(memory_service=restarted), root / "sessions"
    )
    assert settings.relocation_deletion_state() == ({}, (identity,))

    resumed = delete_relocated_meeting(restarted, identity)
    assert resumed.status == "completed", resumed
    assert resumed.pending_roots == ()
    assert settings.relocation_deletion_state() == ({}, ())
    _assert_removed(root, relative)
    _assert_restarted(restarted, identity, relative)
    assert {path: path.read_bytes() for path in controls} == controls


@pytest.mark.parametrize("lose_catalog", [False, True], ids=["retry", "lost-catalog"])
def test_partial_original_unlink_restarts_with_only_verified_authority(
    recording, tmp_path, monkeypatch, lose_catalog
):
    memory, _, identity, relative, controls = recording
    root = memory.data_dir
    audio, transcript, raw = _originals(root, relative)
    preserved = {path: path.read_bytes() for path in (transcript, raw)}
    unlink = Path.unlink

    def interrupt(path, *args, **kwargs):
        if path == raw:
            raise PermissionError("Synthetic native file is still open")
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", interrupt)
        pending = delete_relocated_meeting(memory, identity)

    assert pending.status == "pending", pending
    assert pending.pending_roots == (root,)
    assert not audio.exists()
    assert {path: path.read_bytes() for path in preserved} == preserved
    if lose_catalog:
        _lose_database(root, tmp_path)

    restarted = _restart(root)
    restarted.reconcile()
    _assert_restarted(restarted, identity, relative)
    result = delete_relocated_meeting(restarted, identity)
    if lose_catalog:
        assert result.status == "pending", result
        assert result.pending_roots == (root,)
        assert {path: path.read_bytes() for path in preserved} == preserved
    else:
        assert result.status == "completed", result
        _assert_removed(root, relative)
    assert {path: path.read_bytes() for path in controls} == controls
