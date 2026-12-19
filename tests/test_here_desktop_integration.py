"""Home, catalog and Halo through the production Qt composition root."""

from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from here.application import ApplicationEvent, ApplicationState, EventKind, SourceMode
from here.application.controller import HereApplicationController
from here.application.processing import SessionProcessor
from here.intelligence.assistant_local import Engine
from here.intelligence.assistant_types import Preferences
from here.memory.projects import ProjectStore
from here.memory.service import MemoryService
from here.recording.journal import CaptureJournal
from here.ui.app import HereDesktop
from here.ui.assistant_preferences import project_file, save
from here.ui.contract import ApplicationUiAdapter
from here.ui.fake_controller import FakeApplicationController
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QAbstractButton


@pytest.fixture
def workspace(tmp_path, qapp, qtbot, owned_desktops, monkeypatch):
    root = tmp_path / "data"
    sessions = root / "sessions"
    memory = MemoryService(root, sessions_root=sessions)
    project = ProjectStore(root).create(
        "Órbita", source="microphone", glossary="Aster", capture={"mode": "deferred"}
    )
    assert save(project_file(root, project), Preferences(enabled=True))
    monkeypatch.setattr(qapp, "quit", lambda: None)
    monkeypatch.delenv("HERE_WHISPER_CLI", raising=False)
    monkeypatch.delenv("HERE_WHISPER_MODEL", raising=False)

    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected provider or network access")

    monkeypatch.setattr("socket.socket.connect", forbidden)

    def show(core, mode):
        adapter = ApplicationUiAdapter(core, sessions, memory_service=memory)
        settings = QSettings(str(tmp_path / "here.ini"), QSettings.Format.IniFormat)
        desktop = HereDesktop(qapp, adapter, settings=settings)
        desktop.show()
        home = desktop.main_window
        selector = home.project_bar.selector
        selector.setCurrentIndex(selector.findData(project))
        assert home.capture_options()["project_id"] == project
        home.capture.mode.setCurrentIndex(home.capture.mode.findData(mode))
        assert home.capture_options()["mode"] == mode
        start = home.findChild(QAbstractButton, "startButton")
        qtbot.waitUntil(lambda: start.isEnabled() and not desktop.jobs.busy, timeout=10000)
        return desktop, start

    return memory, project, show


def test_home_audio_only_saves_halo_highlight_in_selected_project(workspace, qtbot):
    memory, project, show = workspace
    requests, provider_calls = [], []
    events: list[ApplicationEvent] = []
    stopped = Event()

    def capture(request, sink):
        requests.append(request)
        journal = CaptureJournal.create(request.output_dir, offline_mode="audio_only")

        def wait():
            pcm = np.full((16000, 1), 1600, dtype=np.int16)
            writer = journal.open_writer(label="microphone", sample_rate=16000, channels=1)
            try:
                writer.write(pcm)
            finally:
                writer.close()
            sink("microphone", pcm, 16000, 1)
            assert stopped.wait(12)
            journal.finish()
            return journal.recording_session()

        return SimpleNamespace(meeting_id=journal.document.capture_id, wait=wait, stop=stopped.set)

    def unexpected(*args, **kwargs):
        provider_calls.append("remote")
        raise AssertionError("Audio-only capture requested transcription")

    core = HereApplicationController(
        capture_factory=capture,
        memory_service=memory,
        live_factory=unexpected,
        processor=SessionProcessor(memory_service=memory, transcribe=unexpected, retry_delays=()),
    )
    desktop, start = show(core, "audio_only")
    desktop.bridge.applicationEvent.connect(events.append)
    home = desktop.main_window
    start.click()
    try:
        qtbot.waitUntil(lambda: bool(requests or provider_calls), timeout=10000)
        assert not provider_calls
        assert requests[0].mode == "audio_only"
        assert requests[0].source_mode is SourceMode.MICROPHONE
        stop = home.findChild(QAbstractButton, "stopButton")
        qtbot.waitUntil(lambda: stop.isVisible() and desktop.overlay.isVisible())
        desktop.overlay.highlightRequested.emit()
        assert len(home.capture.highlights()) == 1
        stop.click()
    finally:
        stopped.set()
        terminal = core.wait_until_terminal(20)
    assert terminal.state is ApplicationState.COMPLETED, terminal.last_error
    qtbot.waitUntil(
        lambda: any(e.kind is EventKind.WORKER_COMPLETED for e in events) and not desktop.jobs.busy,
        timeout=10000,
    )
    (mid,) = [e.details["meeting_id"] for e in events if e.kind is EventKind.MEMORY_INGESTED]
    detail = memory.get_meeting(mid)
    assert detail.audio_assets and not detail.segments and not provider_calls
    store = ProjectStore(memory.data_dir)
    assert store.ids(project) == (mid,)
    (mark,) = store.get(mid)["highlights"]
    assert mark["start"] == 0 and mark["end"] > 0
    assert store.budget(project)[1] == 0


def test_realtime_halo_uses_only_new_confirmed_speech_and_closes(workspace, qtbot, monkeypatch):
    _, project, show = workspace
    core = FakeApplicationController()
    desktop, start = show(core, "realtime")
    home = desktop.main_window
    assistant = desktop.assistant
    assert assistant is not None and assistant.project == project and assistant.enabled
    processed = []
    process = Engine.process

    def observe(engine, text, prefs):
        processed.append(text)
        return process(engine, text, prefs)

    monkeypatch.setattr(Engine, "process", observe)

    def transcript(text, final):
        core.publish(
            ApplicationEvent(
                kind=EventKind.TRANSCRIPT_UPDATED,
                state=core.snapshot.state,
                transcript_text=text,
                transcript_final=final,
            )
        )

    start.click()
    assert core.last_request and core.last_request.mode == "realtime"
    qtbot.waitUntil(lambda: assistant.active and desktop.overlay.isVisible())
    transcript("Here, cuánto es tres por siete?", False)
    question = "Here, cuánto es tres por cinco?"
    transcript(question, True)
    qtbot.waitUntil(assistant.bubble.isVisible)
    assert "15" in assistant.bubble.content.text()
    transcript(question, True)
    transcript(question + "\nSeguimos.", True)
    qtbot.waitUntil(lambda: "Seguimos." in home._confirmed.text() and not assistant.work)
    assert processed == [question, "Seguimos."]
    assert len(assistant.history) == 1

    pause = home.findChild(QAbstractButton, "pauseButton")
    pause.click()
    qtbot.waitUntil(lambda: assistant.paused and not assistant.bubble.isVisible())
    assert assistant.current is None
    pause.click()
    qtbot.waitUntil(lambda: not assistant.paused)
    transcript(question + "\nSeguimos.\nHere, cuánto es cuatro por seis?", True)
    qtbot.waitUntil(assistant.bubble.isVisible)
    assert "24" in assistant.bubble.content.text()
    home.findChild(QAbstractButton, "stopButton").click()
    core.complete()
    qtbot.waitUntil(lambda: not assistant.active and not assistant.bubble.isVisible())
    desktop.request_exit()
    assert assistant.closed
