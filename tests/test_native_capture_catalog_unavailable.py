"""R95 deletion after a normal capture outlives temporary SQLite unavailability."""

from shutil import copytree
from threading import Event

import pytest
from here.application import ApplicationState, HereApplicationController, StartRequest
from here.application.models import SourceMode
from here.application.processing import SessionProcessor
from here.memory.database import Busy, open_library
from here.memory.service import MemoryService
from here.recording.isolated import WindowsRecordingHandle
from here.ui.contract import ApplicationUiAdapter
from test_application_controller import wait_for_state
from test_application_migration import library as library
from test_application_native_recording_deletion import FINAL_TEXT, ORIGINALS, SyntheticLive
from test_memory_capture_ownership import _real_child_factory
from test_memory_delete import _hidden


@pytest.mark.parametrize(
    "busy_until_restart", [False, True], ids=["before-publication", "after-restart"]
)
def test_settings_deletion_accounts_for_originals_created_while_catalog_busy(
    library, tmp_path, monkeypatch, busy_until_restart
):
    memory, _, _ = library
    root = memory.data_dir
    sessions = root / "sessions"
    launch, _ = _real_child_factory(tmp_path, "normal")
    has_audio = Event()
    catalog_available = Event()
    identities = []

    def open_when_available(data_dir):
        if data_dir == root and not catalog_available.is_set():
            raise Busy("Synthetic SQLite contention")
        return open_library(data_dir)

    class Live(SyntheticLive):
        def complete(self):
            # The processor has created the original directory and materialized its audio
            # by this stage. Optionally keep SQLite busy through publication and teardown.
            if not busy_until_restart:
                catalog_available.set()
            return super().complete()

    def forbidden(*args, **kwargs):
        pytest.fail("This test only permits synthetic audio and transcription")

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
        live_factory=lambda *args: Live(),
        processor=SessionProcessor(transcribe=forbidden, memory_service=memory),
        memory_service=memory,
    )
    with monkeypatch.context() as patch:
        patch.setattr("here.memory.service.open_library", open_when_available)
        patch.setattr("socket.socket.connect", forbidden)
        patch.setattr("here.transcription.client.build_client", forbidden)
        controller.start(StartRequest(sessions, source_mode=SourceMode.MICROPHONE))
        try:
            wait_for_state(controller, ApplicationState.RECORDING, timeout=15)
            assert has_audio.wait(10), "Synthetic microphone produced no PCM"
        finally:
            if controller.snapshot.state in (
                ApplicationState.PREPARING,
                ApplicationState.RECORDING,
            ):
                controller.stop()
            terminal = controller.wait_until_terminal(20)

    assert terminal.worker_complete and terminal.state is ApplicationState.COMPLETED
    assert terminal.session_dir is not None and terminal.session_dir.parent == sessions
    (identity,) = identities
    restarted = MemoryService(root, sessions_root=sessions)
    settings = ApplicationUiAdapter(HereApplicationController(memory_service=restarted), sessions)
    if busy_until_restart:
        marker = terminal.session_dir / "memory_pending.json"
        assert marker.is_file(), "The stopped controller must leave publication for recovery"
        settings.discover_recovery()
        assert not marker.exists(), "Startup recovery must publish the completed capture"
    else:
        restarted.reconcile()
    assert FINAL_TEXT in [segment.text for segment in restarted.get_meeting(identity).segments]

    external = tmp_path / "external" / terminal.session_dir.name
    copytree(terminal.session_dir, external)
    controls = {path: path.read_bytes() for path in external.iterdir() if path.is_file()}
    originals = {
        terminal.session_dir / name: (terminal.session_dir / name).read_bytes()
        for name in ORIGINALS
    }
    assert all(originals.values())

    deleted = settings.delete_selected_meeting(identity)

    _hidden(restarted, identity)
    assert {path: path.read_bytes() for path in controls} == controls
    if deleted.status == "pending":
        assert deleted.pending_roots == (root,)
        assert identity in settings.relocation_deletion_state()[1]
        assert {path: path.read_bytes() for path in originals} == originals
    else:
        assert deleted.status == "completed", deleted
        assert deleted.pending_roots == ()
        remaining = [path.name for path in originals if path.exists()]
        assert remaining == [], f"Settings reported completion with native originals: {remaining}"
