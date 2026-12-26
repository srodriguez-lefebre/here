"""The Qt assistant emits decisions only, never the inputs to those decisions."""

from concurrent.futures import Future
from dataclasses import replace
from threading import Event

import pytest
from here import logging_setup
from here.application import ApplicationState
from here.config import paths
from here.intelligence.assistant_types import Card
from here.ui import assistant_halo
from here.ui.assistant_dialog import AssistantDialog
from here.ui.assistant_preferences import load, project_file, save
from here.ui.fake_controller import FakeApplicationController
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QPushButton, QTabWidget
from test_assistant_flow import assistant as assistant
from test_here_desktop_integration import workspace as workspace

PRIVATE = "synthetic-sensitive-detail"


@pytest.fixture
def events(monkeypatch):
    records = []

    def observe(event, **fields):
        records.append((event, {k: v for k, v in fields.items() if v is not None}))

    monkeypatch.setattr(logging_setup, "halo_log", observe)
    monkeypatch.setattr(assistant_halo, "_lookup", lambda *_: pytest.fail("Unexpected lookup"))
    return records


@pytest.mark.parametrize(
    ("mode", "enabled", "reason"),
    [
        ("audio_only", True, "not_live"),
        ("deferred", False, "not_live"),
        ("realtime", False, "disabled"),
        ("live", True, "active"),
        ("realtime", True, "active"),
    ],
)
def test_capture_reports_start_and_first_confirmation_once_across_pause(
    workspace, events, mode, enabled, reason
):
    _, _, show = workspace
    desktop, _ = show(FakeApplicationController(), mode)
    session, halo = desktop._assistance, desktop.assistant
    assert session is not None and halo is not None
    halo.prefs = replace(halo.prefs, enabled=enabled, city=PRIVATE, wake=PRIVATE)
    try:
        for _ in range(2):
            session.state_changed(ApplicationState.PREPARING)
            session.state_changed(ApplicationState.RECORDING)
            for i in range(10):
                session.transcript(f"{PRIVATE} {i}", False)
            session.transcript(PRIVATE, True)
            session.state_changed(ApplicationState.PAUSED)
            session.state_changed(ApplicationState.RECORDING)
            session.transcript(f"{PRIVATE} more", True)
            session.state_changed(ApplicationState.COMPLETED)
        expected = [("session_start", {"mode": mode, "reason": reason})]
        if reason == "active":
            expected.append(("first_confirmed", {"mode": mode}))
        assert events == expected * 2
    finally:
        session.shutdown()


@pytest.mark.parametrize("mode", ["local", PRIVATE])
def test_capture_logs_only_known_modes(workspace, events, monkeypatch, mode):
    _, _, show = workspace
    desktop, _ = show(FakeApplicationController(), "live")
    session = desktop._assistance
    assert session is not None
    monkeypatch.setattr(session.window.capture.mode, "currentData", lambda: mode)
    try:
        session.state_changed(ApplicationState.RECORDING)
        expected = {"reason": "not_live"}
        if mode == "local":
            expected["mode"] = mode
        assert events == [("session_start", expected)]
    finally:
        session.shutdown()


def test_dev_assistance_toggle_persists_only_project_opt_in(workspace, events, monkeypatch):
    memory, project, show = workspace
    monkeypatch.setattr(paths, "is_development", lambda: True)
    path = project_file(memory.data_dir, project)
    initial = replace(load(path), enabled=False, city=PRIVATE)
    assert save(path, initial)
    desktop, _ = show(FakeApplicationController(), "realtime")
    home = desktop.main_window
    button = home.capture.assistant_button
    assert button.isCheckable() and not button.isChecked()
    opened = []

    def track_dialog(dialog):
        opened.append(dialog)
        return 0

    monkeypatch.setattr(AssistantDialog, "exec", track_dialog)
    for enabled in (True, False):
        button.click()
        assert not opened and QApplication.activeModalWidget() is None
        assert button.text() == "Asistencia" and button.isChecked() == enabled
        assert desktop.assistant.enabled == enabled
        assert load(path) == replace(initial, enabled=enabled)
        if enabled:
            selector = home.project_bar.selector
            selector.setCurrentIndex(selector.findData("general"))
            assert not button.isChecked()
            selector.setCurrentIndex(selector.findData(project))
            assert button.isChecked()
    assert events == [
        ("assistance_changed", {"reason": "active"}),
        ("assistance_changed", {"reason": "disabled"}),
    ]


def test_dev_assistance_settings_show_history_and_sync_toggle_on_save(
    workspace, events, monkeypatch
):
    memory, project, show = workspace
    monkeypatch.setattr(paths, "is_development", lambda: True)
    desktop, _ = show(FakeApplicationController(), "realtime")
    capture = desktop.main_window.capture
    assert capture.assistant_button.isCheckable() and capture.assistant_button.isChecked()
    settings = capture.assistant_settings_button
    assert settings.isVisible() and settings.isEnabled()
    assert not settings.icon().isNull() and settings.accessibleName()

    def toggle():
        dialog = QApplication.activeModalWidget()
        assert isinstance(dialog, AssistantDialog)
        try:
            tabs = dialog.findChild(QTabWidget)
            assert tabs is not None
            assert [tabs.tabText(i) for i in range(tabs.count())] == ["Preferencias", "Historial"]
            assert dialog.active.isChecked()
            dialog.active.click()
            next(b for b in dialog.findChildren(QPushButton) if b.text() == "Guardar").click()
        finally:
            if dialog.isVisible():
                dialog.reject()

    QTimer.singleShot(10, toggle)
    settings.click()
    assert not capture.assistant_button.isChecked()
    assert not load(project_file(memory.data_dir, project)).enabled
    assert events == [("assistance_changed", {"reason": "disabled"})]


def test_capture_mode_chooser_keeps_modes_beside_accessible_options_icon(workspace):
    _, _, show = workspace
    desktop, _ = show(FakeApplicationController(), "realtime")
    capture = desktop.main_window.capture
    for mode in ("audio_only", "deferred", "live", "realtime"):
        capture.mode.setCurrentIndex(capture.mode.findData(mode))
        assert desktop.main_window.capture_options()["mode"] == mode
    assert capture.more.isVisible() and not capture.more.icon().isNull()
    assert not capture.more.text() and capture.more.accessibleName()


def test_dev_differentiates_partial_and_confirmed_text_once(workspace, events, monkeypatch):
    _, _, show = workspace
    desktop, _ = show(FakeApplicationController(), "realtime")
    monkeypatch.setattr(paths, "is_development", lambda: True)
    session, halo = desktop._assistance, desktop.assistant
    assert session is not None and halo is not None
    halo.prefs = replace(halo.prefs, enabled=True)
    try:
        for _ in range(2):
            session.state_changed(ApplicationState.RECORDING)
            for _ in range(5):
                session.transcript(PRIVATE, False)
            session.transcript(PRIVATE, True)
            session.transcript(PRIVATE + " more", False)
            session.state_changed(ApplicationState.COMPLETED)
        expected = [
            ("session_start", {"mode": "realtime", "reason": "active"}),
            ("first_partial", {"mode": "realtime"}),
            ("first_confirmed", {"mode": "realtime"}),
        ]
        assert events == expected * 2
    finally:
        session.shutdown()


def test_dev_explains_quiet_detector_without_logging_every_sentence(
    assistant, events, monkeypatch, qtbot
):
    monkeypatch.setattr(paths, "is_development", lambda: True)
    now = [20.0]
    monkeypatch.setattr(assistant_halo, "monotonic", lambda: now[0])
    for t in (20, 21, 25, 30):
        now[0] = t
        assistant.feed("Hola.")
        qtbot.waitUntil(lambda: not assistant.work)
    assistant.feed("¿Cuánto es tres por cinco?")
    qtbot.waitUntil(lambda: assistant.current is not None)
    assert "15" in assistant.current.body
    assert [(name, fields) for name, fields in events if name != "pipeline_timing"] == [
        ("no_match", {}),
        ("no_match", {}),
        ("card_shown", {"category": "calculation"}),
    ]
    timings = [fields for name, fields in events if name == "pipeline_timing"]
    assert len(timings) == 5
    assert all(fields["mode"] == "local" and fields["total_ms"] == 0 for fields in timings)
    assert timings[-1]["category"] == "calculation"
    assert "Hola" not in str(timings) and "cinco" not in str(timings)


def test_suppression_queue_and_mute_do_not_log_card_contents(assistant, events):
    halo = assistant
    halo.prefs = replace(halo.prefs, hourly=2, intensity=1)
    card = Card("tasks", PRIVATE, PRIVATE, quote=PRIVATE, meeting_id=PRIVATE, origin=PRIVATE)
    halo._consider(card)
    halo._consider(card)
    other = replace(card, body=PRIVATE + " next")
    halo._consider(other)
    halo.bubble.pin.setChecked(True)
    halo._consider(replace(other, urgent=True))
    halo._consider(replace(card, body=PRIVATE + " excess"))
    halo._action("skip")
    assert halo.current and halo.current.body == other.body
    halo._consider(card)
    halo._consider(replace(card, category=PRIVATE))
    halo._action("mute")
    halo.feed(PRIVATE)
    assert events == [
        ("card_shown", {"category": "tasks"}),
        ("card_suppressed", {"category": "tasks", "reason": "duplicate"}),
        ("card_suppressed", {"category": "tasks", "reason": "cooldown"}),
        ("card_queued", {"category": "tasks"}),
        ("card_suppressed", {"category": "tasks", "reason": "card_limit"}),
        ("card_shown", {"category": "tasks"}),
        ("card_suppressed", {"category": "tasks", "reason": "skipped"}),
        ("card_suppressed", {"reason": "category_disabled"}),
        ("muted", {}),
    ]


@pytest.mark.parametrize(
    "reason", ["busy", "request_limit", "no_result", "worker_error", "timeout"]
)
def test_lookup_fallback_preserves_card_and_omits_query_and_exception(assistant, events, reason):
    halo = assistant
    card = Card(
        "search", PRIVATE, PRIVATE, query=PRIVATE, url=PRIVATE, urgent=True, wake_directed=True
    )
    if reason in {"busy", "request_limit"}:
        halo.prefs = replace(halo.prefs, requests=0 if reason == "request_limit" else 4)
        if reason == "busy":
            for i in range(3):
                halo.pending[Future()] = (float("inf"), replace(card, query=f"other {i}"), Event())
        halo._consider(card)
    else:
        future: Future[Card | None] = Future()
        if reason == "no_result":
            future.set_result(None)
        elif reason == "worker_error":
            future.set_exception(RuntimeError(PRIVATE))
        cancelled = Event()
        halo.pending[future] = (0 if reason == "timeout" else float("inf"), card, cancelled)
        halo._poll()
        assert cancelled.is_set() == (reason != "no_result")
    assert halo.current and halo.current.title == PRIVATE
    assert events == [
        ("card_fallback", {"category": "search", "reason": reason}),
        ("card_shown", {"category": "search"}),
    ]


@pytest.mark.parametrize("case", ["offline", "limit", "failed", "echo", "answer"])
def test_open_question_never_repeats_the_input(assistant, qtbot, monkeypatch, events, case):
    assistant.prefs = replace(
        assistant.prefs, ai=case != "offline", requests=0 if case == "limit" else 4
    )
    question = "¿Cómo podemos organizar la revisión?"
    reply = "Separá la revisión en dos etapas."
    calls = []

    def fake_evaluate(payload, prefs, cancelled):
        calls.append(payload.utterance)
        if case == "failed":
            return assistant_halo.semantic.SemanticOutcome("silent", reason="api_error")
        return assistant_halo.semantic.SemanticOutcome(
            "direct_answer", Card("questions", "Respuesta", question if case == "echo" else reply)
        )

    monkeypatch.setattr(assistant_halo.semantic, "evaluate", fake_evaluate)
    assistant.feed(question)
    qtbot.waitUntil(lambda: not assistant.work and not assistant.pending)
    assert len(calls) == (0 if case in ("offline", "limit") else 1)
    assert "revisión" not in repr(events)
    if case == "answer":
        assert assistant.current and assistant.current.body == reply
        assert assistant.history == [assistant.current]
    else:
        assert assistant.current is None and not assistant.bubble.isVisible()
        assert not assistant.history and not assistant.waiting
        assert all(event != "card_shown" for event, _ in events)


def test_local_project_answers_survive_open_question_suppression(assistant, qtbot, events):
    quote = "Decidimos que la instalación es el jueves."
    assistant.set_context(
        [dict(meeting_id="meeting", title="Taller", started_at="2026", text=quote)]
    )
    assistant.feed("¿Cuándo es la instalación?")
    qtbot.waitUntil(lambda: not assistant.work and not assistant.pending)
    assert assistant.current and assistant.current.quote == quote
    assert assistant.current.meeting_id == "meeting" and "jueves" in assistant.current.body
    assert not any(event == "card_fallback" for event, _ in events)


def test_failed_detector_and_context_leave_no_private_error_details(workspace, events):
    _, _, show = workspace
    desktop, _ = show(FakeApplicationController(), "live")
    session, halo = desktop._assistance, desktop.assistant
    assert session is not None and halo is not None
    try:
        session.loading = 42
        session._finished(42, "assistant-context", None, RuntimeError(PRIVATE))
        failed: Future[list[Card]] = Future()
        failed.set_exception(ValueError(PRIVATE))
        halo.work.append(failed)
        halo._poll()
        assert events == [
            ("worker_error", {"reason": "context"}),
            ("worker_error", {"reason": "detector"}),
        ]
    finally:
        session.shutdown()
