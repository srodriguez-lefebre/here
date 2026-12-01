"""R95 originals from a capture whose hardware helper failed before ready."""

import json
from shutil import copytree
from threading import Event

import pytest
import soundfile as sf
from fixtures.m5_settings_cases import DATA_ROOT_RELOCATION
from here.application import ApplicationState, HereApplicationController, StartRequest
from here.application.models import SourceMode
from here.application.processing import SessionProcessor
from here.recording.isolated import WindowsRecordingHandle
from here.recording.models import CaptureFailed
from here.ui.contract import ApplicationUiAdapter
from memory_fixtures import MEETING_ID
from test_application_controller import FakeLive
from test_application_migration import library as library
from test_application_native_recording_deletion import _assert_restarted, _move, _restart
from test_memory_capture_ownership import _real_child_factory

OPEN_FAILURE = "Synthetic startup device failed after the first PCM checkpoint"

# The real parent starts the child and creates/leases the journal. The injected
# hardware action writes real PCM and never emits the ready message. The real
# helper dispatcher translates the startup exception into an IPC error.
FAIL_BEFORE_READY = '''
import numpy as np
from here.recording import helper_worker

def fails_before_ready(parameters, emit):
    journal = CaptureJournal.load(Path(parameters["sessions_root"]), parameters["capture_id"])
    writer = journal.open_writer(label="microphone", sample_rate=8000, channels=1)
    writer.write(np.full((1024, 1), 1234, dtype=np.int16))
    writer.close()
    error = OSError(__FAILURE__)
    journal.finish(error)
    raise error

helper_worker._capture = fails_before_ready
from here.recording.helper_worker import run
'''


@pytest.mark.parametrize("outcome", ["active-only", "retained-copy", "cancel-before-handoff"])
def test_confirmed_delete_purges_originals_when_native_start_failed_before_ready(
    library, tmp_path, monkeypatch, outcome
):
    memory, fixed_file, _ = library
    root = memory.data_dir
    sessions = root / "sessions"
    launch, helpers = _real_child_factory(tmp_path, "normal")
    script = tmp_path / "fake_hardware.py"
    script.write_text(
        script.read_text(encoding="utf-8").replace(
            "from here.recording.helper_worker import run",
            FAIL_BEFORE_READY.replace("__FAILURE__", repr(OPEN_FAILURE)),
        ),
        encoding="utf-8",
    )

    def forbidden(*args, **kwargs):
        pytest.fail("Startup-failure persistence must not invoke any provider")

    monkeypatch.setattr("socket.socket.connect", forbidden)
    monkeypatch.setattr("here.transcription.client.build_client", forbidden)

    returned = []
    startup_failures = []
    cancel_before_handoff = outcome == "cancel-before-handoff"
    failure_observed = Event()
    handoff = Event()
    imported = sessions / DATA_ROOT_RELOCATION["session_origin"] / "audio.wav"
    imported_audio = imported.read_bytes()

    def capture(request, sink):
        try:
            handle = WindowsRecordingHandle(
                request.source_mode.value,
                sessions_root=request.output_dir,
                helper_factory=launch,
                block_sink=sink,
            )
        except CaptureFailed as exc:
            startup_failures.append(exc)
            if cancel_before_handoff:
                failure_observed.set()
                assert handoff.wait(10), "Test did not release the startup failure"
            raise
        returned.append(handle)
        return handle

    controller = HereApplicationController(
        capture_factory=capture,
        live_factory=lambda *args: FakeLive(),
        processor=SessionProcessor(transcribe=forbidden, memory_service=memory),
        memory_service=memory,
    )
    events = []
    controller.subscribe(events.append)
    controller.start(StartRequest(sessions, source_mode=SourceMode.MICROPHONE))
    if cancel_before_handoff:
        try:
            assert failure_observed.wait(15), "Startup helper did not report the failure"
            assert controller.snapshot.state is ApplicationState.PREPARING
            controller.cancel()
        finally:
            handoff.set()
    terminal = controller.wait_until_terminal(25)
    assert terminal.worker_complete
    assert not returned
    (failure,) = startup_failures
    assert failure.session.sources[0].frames == 1024
    assert len(helpers) == 1 and helpers[0].process.poll() == 1
    assert all(event.state is not ApplicationState.RECORDING for event in events)

    identity = failure.session.meeting_id
    journal = failure.session.journal
    assert identity is not None and journal is not None
    if cancel_before_handoff:
        assert terminal.state is ApplicationState.CANCELLED
        assert not terminal.recoverable and terminal.session_dir is None
        assert memory.show(identity) is None
        assert not journal.destination.exists()
        assert not journal.directory.exists()
        assert imported.read_bytes() == imported_audio
        return

    assert terminal.state is ApplicationState.FAILED
    assert terminal.recoverable and terminal.memory_warning is None
    assert terminal.last_error is not None and terminal.last_error.stage == "capture"
    assert terminal.last_error.message == OPEN_FAILURE
    directory = terminal.session_dir
    assert directory == journal.destination and directory.parent == sessions
    assert memory.get_meeting(identity).audio_assets
    metadata = json.loads((directory / "session.json").read_bytes())
    assert metadata["meeting_id"] == identity
    assert metadata["status"] == "failed" and metadata["recoverable_audio"] == "audio.wav"
    assert not (directory / "memory_pending.json").exists()
    relative = directory.relative_to(root)
    original_names = (metadata["recoverable_audio"], metadata["capture_sources"][0]["audio_file"])
    assert all(sf.info(directory / name).frames > 0 for name in original_names)

    # Identical native-shaped material in another location has no custody.
    foreign = sessions / "foreign" / directory.name
    external = tmp_path / "external" / directory.name
    for copy in (foreign, external):
        copytree(directory, copy)
    imported_relative = relative.parent / DATA_ROOT_RELOCATION["session_origin"] / "audio.wav"
    controls = {
        path: path.read_bytes()
        for path in (root / imported_relative, foreign / "audio.wav", external / "audio.wav")
    }

    move_first = outcome == "retained-copy"
    active = _move(memory, fixed_file, tmp_path / "after-failed-start") if move_first else memory
    roots = (root, active.data_dir) if move_first else (root,)
    for copy in roots:
        assert all((copy / relative / name).is_file() for name in original_names)
        assert active.get_meeting(MEETING_ID).audio_assets
    adapter = ApplicationUiAdapter(
        HereApplicationController(memory_service=active), active.data_dir / "sessions"
    )
    result = adapter.delete_selected_meeting(identity)
    assert result.status == "completed", result

    for copy in roots:
        remaining = [name for name in original_names if (copy / relative / name).exists()]
        assert remaining == [], f"Originals retained in {copy.name}: {remaining}"
        _assert_restarted(_restart(copy), identity, relative)
    assert {path: path.read_bytes() for path in controls} == controls
    assert (active.data_dir / imported_relative).read_bytes() == controls[root / imported_relative]
