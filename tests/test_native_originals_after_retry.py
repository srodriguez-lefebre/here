"""R95 custody after a real status-only retry of an app-owned capture."""

import json
from threading import Event

import pytest
from fixtures.m5_settings_cases import DATA_ROOT_RELOCATION
from here.application import ApplicationState, HereApplicationController, StartRequest
from here.application.models import SourceMode
from here.application.processing import SessionProcessingFailed, SessionProcessor
from here.application.recovery import RecoveryService
from here.memory.service import MemoryService
from here.recording.isolated import WindowsRecordingHandle
from here.ui.contract import ApplicationUiAdapter
from memory_fixtures import MEETING_ID
from test_application_controller import FakeLive, wait_for_state
from test_application_migration import library as library
from test_application_native_recording_deletion import _assert_restarted, _move, _restart
from test_application_native_recording_deletion import recording as recording
from test_memory_capture_ownership import _real_child_factory
from test_memory_delete import _hidden


class OfflineCapture(FakeLive):
    def submit_block(self, *args):
        pass

    def invalidate(self, error):
        pass

    def complete(self):
        raise OSError("Synthetic live provider unavailable")

    def chunk_metadata(self):
        return []


@pytest.fixture
def retried_capture(library, tmp_path, monkeypatch, request):
    memory, fixed_file, _ = library
    sessions = memory.data_dir / "sessions"
    launch, helpers = _real_child_factory(tmp_path, "normal")
    has_audio = Event()
    identities = []
    attempts = []
    cancel_retry = getattr(request, "param", "failed") == "cancelled"
    retry_started = Event()
    release_retry = Event()

    def forbidden(*args, **kwargs):
        pytest.fail("This test must not use network transport")

    def fail_transcription(session, **kwargs):
        assert session.sources[0].frames > 0
        attempt = f"Synthetic offline provider failure {len(attempts) + 1}"
        attempts.append(attempt)
        if cancel_retry and len(attempts) == 2:
            retry_started.set()
            assert release_retry.wait(10), "Test did not release the retry provider"
            raise InterruptedError("Synthetic provider stopped after cancellation")
        raise OSError(attempt)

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
        live_factory=lambda *args: OfflineCapture(),
        processor=SessionProcessor(
            transcribe=fail_transcription, retry_delays=(), memory_service=memory
        ),
        memory_service=memory,
    )
    controller.start(StartRequest(sessions, source_mode=SourceMode.MICROPHONE))
    try:
        wait_for_state(controller, ApplicationState.RECORDING, timeout=15)
        assert has_audio.wait(10), "Synthetic microphone produced no PCM"
    finally:
        if controller.snapshot.state in (ApplicationState.PREPARING, ApplicationState.RECORDING):
            controller.stop()
        first = controller.wait_until_terminal(20)
    assert first.worker_complete and first.state is ApplicationState.FAILED and first.recoverable
    assert first.memory_warning is None
    assert first.session_dir is not None and first.session_dir.parent == sessions
    assert len(helpers) == 1 and helpers[0].process.poll() == 0
    (identity,) = identities
    (initial_failure,) = attempts
    directory = first.session_dir
    revision = memory.active_revision(identity)
    assert revision is not None
    initial = memory.get_meeting(identity)
    assert initial.audio_assets
    errors = directory / "errors.json"
    original_errors = errors.read_bytes()
    assert initial_failure.encode() in original_errors

    controller.retry(directory)
    if cancel_retry:
        try:
            assert retry_started.wait(10), "Retry did not reach the synthetic provider"
            controller.cancel()
        finally:
            release_retry.set()
    second = controller.wait_until_terminal(20)
    expected = ApplicationState.CANCELLED if cancel_retry else ApplicationState.FAILED
    assert second.worker_complete and second.state is expected and second.recoverable
    assert second.memory_warning is None
    assert second.session_dir == directory
    assert len(attempts) == 2
    if cancel_retry:
        assert b"processing_cancelled" in (directory / "events.json").read_bytes()
    else:
        assert errors.read_bytes() != original_errors
        assert attempts[1].encode() in errors.read_bytes()
    assert json.loads((directory / "session.json").read_bytes())["status"] == expected.value
    assert not (directory / "memory_pending.json").exists()

    # The successful status-only publication leaves the immutable catalog revision intact.
    assert memory.active_revision(identity) == revision
    after_retry = memory.get_meeting(identity)
    assert after_retry.revisions == initial.revisions
    assert after_retry.audio_assets == initial.audio_assets
    assert (directory / "audio.wav").is_file()
    imported = sessions / DATA_ROOT_RELOCATION["session_origin"] / "audio.wav"
    return memory, fixed_file, identity, directory.relative_to(memory.data_dir), imported


def _delete(memory, identity):
    adapter = ApplicationUiAdapter(
        HereApplicationController(memory_service=memory), memory.data_dir / "sessions"
    )
    return adapter.delete_selected_meeting(identity)


@pytest.mark.parametrize(
    ("retried_capture", "drift"),
    [("failed", False), ("failed", True), ("cancelled", False)],
    ids=["published-retry", "drift-then-restore", "cancelled-retry"],
    indirect=["retried_capture"],
)
def test_confirmed_deletion_accepts_latest_owned_status_only_publication(
    retried_capture, tmp_path, drift
):
    memory, fixed_file, identity, relative, imported = retried_capture
    root = memory.data_dir
    directory = root / relative
    errors = directory / "errors.json"
    published_errors = errors.read_bytes()
    imported_audio = imported.read_bytes()
    if drift:
        changed = published_errors + b" "
        errors.write_bytes(changed)
        pending = _delete(_restart(root), identity)
        assert pending.status == "pending"
        assert pending.pending_roots == (root,)
        assert errors.read_bytes() == changed
        assert (directory / "audio.wav").exists()
        _hidden(_restart(root), identity)
        errors.write_bytes(published_errors)

    restarted = _restart(root)
    result = _delete(restarted, identity)
    assert result.status == "completed", result
    assert not (directory / "audio.wav").exists()
    assert not errors.exists()
    assert imported.read_bytes() == imported_audio
    _assert_restarted(_restart(root), identity, relative)

    later = _move(restarted, fixed_file, tmp_path / "after-delete")
    _assert_restarted(later, identity, relative)
    assert not (later.data_dir / relative / "audio.wav").exists()
    assert later.get_meeting(MEETING_ID).audio_assets


def test_move_and_confirmed_deletion_accept_latest_owned_status_only_publication(
    retried_capture, tmp_path
):
    memory, fixed_file, identity, relative, imported = retried_capture
    imported_audio = imported.read_bytes()
    root = memory.data_dir
    active = _move(memory, fixed_file, tmp_path / "after-retry")
    active_original = active.data_dir / relative / "audio.wav"
    assert active_original.is_file()

    result = _delete(active, identity)
    assert result.status == "completed", result
    assert not active_original.exists()
    assert not (root / relative / "audio.wav").exists()
    assert imported.read_bytes() == imported_audio
    assert (active.data_dir / imported.relative_to(root)).read_bytes() == imported_audio
    for copy in (root, active.data_dir):
        _assert_restarted(_restart(copy), identity, relative)


@pytest.mark.parametrize(
    ("edited_before_retry", "file_entry"),
    [
        pytest.param(False, False, id="unchanged"),
        pytest.param(True, False, id="prior-drift"),
        pytest.param(False, True, id="existing-audio-entry"),
    ],
)
def test_status_only_retry_respects_preexisting_transcript_ownership(
    recording, tmp_path, monkeypatch, edited_before_retry, file_entry
):
    memory, fixed_file, identity, relative, _ = recording
    root = memory.data_dir
    directory = root / relative
    markdown = directory / "transcript.md"
    prior = markdown.read_bytes()
    assert prior
    if edited_before_retry:
        markdown.write_bytes(prior + b"\nExternal synthetic edit before retry.\n")
    expected = markdown.read_bytes()
    before = memory.get_meeting(identity)

    def fail_transcription(*args, **kwargs):
        raise OSError("Synthetic retry provider failure after initial transcription")

    processor = SessionProcessor(
        transcribe=fail_transcription, retry_delays=(), memory_service=memory
    )
    if file_entry:
        monkeypatch.setenv("OPENAI_API_KEY", "synthetic-test-key")
        with pytest.raises(SessionProcessingFailed, match="Transcription failed"):
            processor.transcribe_audio_path(directory / "audio.wav", directory.parent)
    else:
        controller = HereApplicationController(processor=processor, memory_service=memory)
        controller.retry(directory)
        terminal = controller.wait_until_terminal(20)
        assert terminal.worker_complete and terminal.state is ApplicationState.FAILED
        assert terminal.memory_warning is None
    assert memory.get_meeting(identity).revisions == before.revisions
    assert markdown.read_bytes() == expected

    if edited_before_retry:
        pending = _delete(_restart(root), identity)
        assert pending.status == "pending"
        assert pending.pending_roots == (root,)
        assert markdown.read_bytes() == expected
        assert (directory / "audio.wav").is_file()
        _hidden(_restart(root), identity)
    else:
        active = _move(memory, fixed_file, tmp_path / "after-completed-retry")
        copied = active.data_dir / relative / "transcript.md"
        assert copied.read_bytes() == prior
        result = _delete(active, identity)
        assert result.status == "completed", result
        assert not markdown.exists()
        assert not copied.exists()
        for library_root in (root, active.data_dir):
            _assert_restarted(_restart(library_root), identity, relative)


def test_status_only_retry_replays_after_postimage_preceded_sql(recording, monkeypatch):
    memory, _, identity, relative, _ = recording
    root = memory.data_dir
    directory = root / relative
    marker = directory / "memory_pending.json"
    revision = memory.active_revision(identity)

    class ProcessDeath(BaseException):
        pass

    def fail_transcription(*args, **kwargs):
        raise OSError("Synthetic provider failure before catalog commit")

    def interrupt_before_state_write(*args, **kwargs):
        raise ProcessDeath()

    processor = SessionProcessor(
        transcribe=fail_transcription, retry_delays=(), memory_service=memory
    )
    with monkeypatch.context() as patch:
        patch.setattr(MemoryService, "finish_attempt", interrupt_before_state_write)
        with pytest.raises(ProcessDeath):
            processor.retry(directory)

    assert json.loads((directory / "session.json").read_bytes())["status"] == "failed"
    assert json.loads(marker.read_bytes())["intent"] == "status"
    restarted = _restart(root)
    RecoveryService(root / "sessions", memory_service=restarted).discover()
    assert not marker.exists()
    assert restarted.active_revision(identity) == revision

    result = _delete(restarted, identity)
    assert result.status == "completed", result
    assert not (directory / "audio.wav").exists()
    assert not (directory / "transcript.md").exists()
    _assert_restarted(restarted, identity, relative)
