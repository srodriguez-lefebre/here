"""Home, catalog and Halo through the production Qt composition root."""

from dataclasses import replace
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
from here.ui.assistant_preferences import load, project_file, save
from here.ui.contract import ApplicationUiAdapter
from here.ui.fake_controller import FakeApplicationController
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QAbstractButton, QApplication


@pytest.fixture
def workspace(tmp_path, qapp, qtbot, owned_desktops, monkeypatch):
    root = tmp_path / "data"
    sessions = root / "sessions"
    memory = MemoryService(root, sessions_root=sessions)
    project = ProjectStore(root).create(
        "Órbita", source="microphone", glossary="Aster", capture={"mode": "deferred"}
    )
    assert save(project_file(root, project), Preferences(enabled=True))
    monkeypatch.setattr(QApplication, "quit", staticmethod(lambda: None))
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
        assert start is not None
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
    assert isinstance(mid, str)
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

    def observe(engine, text, prefs, **kwargs):
        processed.append(text)
        return process(engine, text, prefs, **kwargs)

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


def test_cancelled_capture_drops_context_before_any_retry(workspace, qtbot):
    _, _, show = workspace
    core = FakeApplicationController()
    desktop, start = show(core, "realtime")
    start.click()
    home = desktop.main_window
    home.accept_live_text("No uses esta frase para otra reunión")
    home.mark_moment()
    qtbot.waitUntil(lambda: len(home.capture.highlights()) == 1)
    core.cancel()
    assert not home._capturing
    assert not home._live_text and not home._confirmed.text()
    assert not home.capture.highlights()
    assert not desktop._assistance.confirmed
    assert not desktop.assistant.history
    qtbot.waitUntil(lambda: not desktop.jobs.busy)


def test_quick_assistance_toggle_during_capture_discards_old_speech(workspace, qtbot):
    _, _, show = workspace
    core = FakeApplicationController()
    desktop, start = show(core, "realtime")
    session, assistant = desktop._assistance, desktop.assistant
    toggle = desktop.main_window.capture.assistant_button
    assert toggle.isCheckable() and toggle.isChecked()
    start.click()
    qtbot.waitUntil(lambda: assistant.active and not desktop.jobs.busy)
    session.loading = 812
    session.transcript("Here, cuánto es tres por cinco?", True)
    assert session.pending
    toggle.click()
    assert not assistant.enabled and not session.pending and session.loading is None
    first = "Here, cuánto es tres por cinco? Here, cuánto es dos por dos?"
    session.transcript(first, True)
    toggle.click()
    assert assistant.enabled and toggle.isChecked()
    session._finished(812, "assistant-context", [], None)
    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    assert not assistant.buffer and not assistant.work and not assistant.current
    session.transcript(first + " Here, cuánto es cuatro por seis?", True)
    qtbot.waitUntil(lambda: assistant.current is not None)
    assert "24" in assistant.current.body
    toggle.click()
    assert not assistant.current and not assistant.bubble.isVisible()
    core.cancel()


@pytest.mark.parametrize("paused", [False, True], ids=["recording", "paused"])
def test_halo_menu_toggles_project_assistance_without_changing_capture(
    workspace, qtbot, monkeypatch, paused
):
    memory, project, show = workspace
    path = project_file(memory.data_dir, project)
    prefs = Preferences(enabled=True, web=True, ai=False, city="Salto", hourly=17)
    assert save(path, prefs)
    core = FakeApplicationController()
    desktop, start = show(core, "realtime")
    session, assistant = desktop._assistance, desktop.assistant
    home = desktop.main_window
    toggle = home.capture.assistant_button
    configured = []
    monkeypatch.setattr(assistant, "configure", lambda: configured.append(assistant.project))
    start.click()
    qtbot.waitUntil(lambda: assistant.active and not desktop.jobs.busy)
    pause = home.findChild(QAbstractButton, "pauseButton")
    if paused:
        pause.click()
        qtbot.waitUntil(lambda: assistant.paused)
    commands = core.command_log.copy()
    state = ApplicationState.PAUSED if paused else ApplicationState.RECORDING

    def menu_actions():
        menu = desktop.overlay.build_context_menu()
        actions = [a for a in menu.actions() if a.isVisible() and not a.isSeparator()]
        labels = [a.text().replace("&", "") for a in actions]
        index = labels.index("Destacar momento") + 1
        return actions[index], actions[index + 1 :]

    old = "Here, cuánto es tres por cinco?"
    for enabled, label in ((False, "Detener asistencia"), (True, "Activar asistencia")):
        action, _ = menu_actions()
        assert action.text().replace("&", "") == label
        assert action.isEnabled() and not action.icon().isNull()
        action.trigger()
        assert not configured
        assert load(path) == assistant.prefs == replace(prefs, enabled=enabled)
        assert toggle.isChecked() == enabled and assistant.paused == paused
        assert core.command_log == commands and core.snapshot.state == state
        assert assistant.active and desktop.overlay.isVisible()
        assert home.capture.mode.currentData() == "realtime"
        if not enabled:
            session.transcript(old, True)

    _, rest = menu_actions()
    (settings,) = [a for a in rest if "asistencia" in a.text().casefold()]
    settings.trigger()
    assert configured == [project]
    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    if paused:
        pause.click()
        qtbot.waitUntil(lambda: not assistant.paused)
    session.transcript(old + " Here, cuánto es cuatro por seis?", True)
    qtbot.waitUntil(lambda: bool(assistant.current) and not assistant.work)
    assert "24" in assistant.current.body and len(assistant.history) == 1
    core.cancel()


def test_halo_menu_resumes_session_mute_without_replaying_speech(workspace, qtbot):
    _, _, show = workspace
    core = FakeApplicationController()
    desktop, start = show(core, "realtime")
    session, assistant = desktop._assistance, desktop.assistant
    start.click()
    qtbot.waitUntil(lambda: assistant.active and not desktop.jobs.busy)
    previous = assistant.prefs
    spoken = "Here, cuánto es dos por siete?"
    session.transcript(spoken, True)
    qtbot.waitUntil(lambda: assistant.current is not None)
    assistant._action("mute")
    assert assistant.muted and assistant.enabled
    spoken += " Here, cuánto es dos por cinco?"
    session.transcript(spoken, True)
    menu = desktop.overlay.build_context_menu()
    (resume,) = [a for a in menu.actions() if a.objectName() == "toggleAssistanceAction"]
    assert resume.text() == "Activar asistencia"
    resume.trigger()
    assert not assistant.muted and assistant.prefs == previous
    session.transcript(spoken + " Here, cuánto es tres por seis?", True)
    qtbot.waitUntil(lambda: assistant.current is not None and not assistant.work)
    assert "18" in assistant.current.body and len(assistant.history) == 2
    core.cancel()


def test_quick_assistance_toggle_does_not_change_audio_only_mode(workspace):
    _, _, show = workspace
    desktop, _ = show(FakeApplicationController(), "audio_only")
    capture = desktop.main_window.capture
    assert capture.assistant_button.isCheckable() and capture.assistant_button.isChecked()
    assert "Tiempo real" in capture.status.text() and "Por intervalos" in capture.status.text()
    capture.assistant_button.click()
    assert not desktop.assistant.enabled and "Tiempo real" not in capture.status.text()
    capture.assistant_button.click()
    assert desktop.assistant.enabled and capture.mode.currentData() == "audio_only"
    capture.mode.setCurrentIndex(capture.mode.findData("live"))
    assert "Tiempo real" not in capture.status.text() and capture.assistant_button.isChecked()


def test_queued_transcript_cannot_inherit_later_network_consent(workspace, qtbot, monkeypatch):
    _, _, show = workspace
    core = FakeApplicationController()
    desktop, start = show(core, "realtime")
    start.click()
    session, assistant = desktop._assistance, desktop.assistant
    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    session.loading = 812
    session.transcript("Here, buscá título de ejemplo", True)
    assert session.pending

    def consent():
        assistant.prefs = replace(assistant.prefs, web=True)

    monkeypatch.setattr(assistant, "configure", consent)
    session.configure()
    assert not session.pending
    session._finished(812, "assistant-context", [], None)
    assert not assistant.buffer
    core.cancel()


def test_exit_waits_for_the_queued_assignment_even_after_fast_completion(
    workspace, qtbot, monkeypatch
):
    from here.application.models import ApplicationSnapshot

    memory, project, show = workspace
    core = HereApplicationController(memory_service=memory)
    desktop, _ = show(core, "audio_only")
    quitting = []
    monkeypatch.setattr(QApplication, "quit", staticmethod(lambda: quitting.append(True)))
    desktop.main_window._capturing = {"project_id": project, "mode": "audio_only"}
    desktop._application_event(
        ApplicationEvent(EventKind.STATE_CHANGED, ApplicationState.PREPARING)
    )
    core._snapshot = ApplicationSnapshot(state=ApplicationState.COMPLETED, worker_complete=True)
    desktop.request_exit()
    assert not quitting
    desktop._application_event(
        ApplicationEvent(EventKind.WORKER_COMPLETED, ApplicationState.COMPLETED)
    )
    desktop._check_exit()
    assert quitting == [True]


def test_exit_after_capture_thread_fails_to_start(workspace, monkeypatch):
    from threading import Thread

    memory, _, show = workspace
    core = HereApplicationController(memory_service=memory)
    desktop, _ = show(core, "audio_only")
    quitting = []
    monkeypatch.setattr(QApplication, "quit", staticmethod(lambda: quitting.append(True)))
    start_worker = Thread.start

    def start(thread):
        if thread.name == "here-application-job":
            raise RuntimeError("cannot launch")
        return start_worker(thread)

    monkeypatch.setattr(Thread, "start", start)
    with pytest.raises(RuntimeError, match="cannot launch"):
        desktop.controller.start_recording()
    assert core.snapshot.worker_complete
    assert core.snapshot.state is ApplicationState.FAILED
    desktop.request_exit()
    assert quitting == [True]
