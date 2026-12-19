"""Synthetic GUI flow with no device, library or network."""

import os
from dataclasses import replace
from pathlib import Path
from threading import Event, get_ident
from time import monotonic

import pytest
from here.intelligence.assistant_types import Preferences
from here.ui.assistant_dialog import AssistantDialog
from here.ui.assistant_halo import HaloAssistant
from here.ui.assistant_preferences import load, project_file, save
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QTabWidget, QWidget


@pytest.fixture
def assistant(qtbot, tmp_path):
    host, overlay = QWidget(), QWidget()
    qtbot.addWidget(host)
    qtbot.addWidget(overlay)
    overlay.setGeometry(400, 600, 70, 70)
    overlay.show()
    a = HaloAssistant(host, overlay, tmp_path)
    a.set_project("demo")
    a.prefs = Preferences(enabled=True, intensity=2)
    a.begin()
    yield a
    a.shutdown()


@pytest.mark.parametrize("dark", [False, True])
def test_interventions(assistant, qtbot, dark, record_property):
    a = assistant
    if os.getenv("HERE_ASSISTANT_SCREENSHOTS"):
        from PySide6.QtGui import QFontDatabase

        for name in ("segoeui", "segoeuib", "seguisb"):
            QFontDatabase.addApplicationFont(f"C:/Windows/Fonts/{name}.ttf")
    original = QApplication.palette()
    palette = QPalette(original)
    palette.setColor(QPalette.ColorRole.Window, QColor("#171725" if dark else "white"))
    QApplication.setPalette(palette)
    try:
        a.set_context(
            [
                dict(
                    meeting_id="id",
                    title="Costos",
                    started_at="2026",
                    text="El monitor cuesta 120 USD.",
                )
            ]
        )
        start = monotonic()
        for i in range(5):
            a.feed(f"Pendiente: revisar propuesta del equipo {i}")
        qtbot.waitUntil(lambda: bool(a.current and "equipo 4" in a.current.body))
        record_property("five_tasks_ms", round((monotonic() - start) * 1000))
        assert len(a.history) == 1
        assert a.bubble.windowFlags() & Qt.WindowType.WindowDoesNotAcceptFocus
        assert a.bubble.area.height() > 64
        a.bubble.pin.click()
        assert not a.bubble.expiry.isActive()
        a.feed("El monitor cuesta 140 USD.")
        qtbot.waitUntil(lambda: len(a.history) == 2)
        assert a.current.category == "tasks"
        a.bubble.yes.click()
        assert a.history[0].feedback == 1
        if path := os.getenv("HERE_ASSISTANT_SCREENSHOTS"):
            qtbot.wait(260)
            assert a.bubble.grab().save(str(Path(path) / f"bubble-{dark}.png"))
            dialog = AssistantDialog(a.host, a.prefs, a.history, a._source, a._vote)
            dialog.show()
            qtbot.wait(80)
            assert dialog.grab().save(str(Path(path) / f"dialog-{dark}.png"))
            tabs = dialog.findChild(QTabWidget)
            assert tabs
            tabs.setCurrentIndex(1)
            qtbot.wait(50)
            assert dialog.grab().save(str(Path(path) / f"history-{dark}.png"))
            dialog.close()
        a._action("close")
        with qtbot.waitSignal(a.evidenceRequested) as signal:
            a.bubble.source.click()
        assert signal.args == ["id", "El monitor cuesta 120 USD."]
        a._action("mute")
        a.feed("¿Cuánto es 34 + 10?")
        assert not a.work and not a.bubble.isVisible()
    finally:
        QApplication.setPalette(original)


def test_consent_and_project(assistant, qtbot, tmp_path):
    a = assistant

    def edit():
        dialog = QApplication.activeModalWidget()
        assert isinstance(dialog, AssistantDialog)
        dialog.city.setText("Rosario")
        dialog.web.setChecked(True)
        dialog.accept()

    QTimer.singleShot(10, edit)
    a.configure()
    a.set_project("../other")
    assert not a.enabled
    a.set_project("demo")
    assert a.enabled and a.prefs.city == "Rosario" and a.prefs.web
    path = project_file(tmp_path, "demo")
    path.write_text(path.read_text().replace("true", '"false"'))
    assert not load(path).enabled
    assert save(path, Preferences())


def test_worker_and_budget(assistant, qtbot, monkeypatch):
    a = assistant
    threads = []
    release = Event()

    def fake(card, prefs, cancelled):
        threads.append(get_ident())
        release.wait(2)
        return replace(card, body="Simulado")

    monkeypatch.setattr("here.ui.assistant_halo._lookup", fake)
    a.prefs = replace(a.prefs, web=True, city="Rosario", requests=1)
    a.feed("Qué lindo día, voy a salir.", final=False)
    assert not a.work
    a.feed("Qué lindo día, voy a salir.")
    qtbot.waitUntil(lambda: bool(threads))
    a.feed("Qué lindo día, voy a salir.")
    a.feed("¿Qué es el sol?")
    qtbot.waitUntil(lambda: bool(a.history))
    assert threads == [threads[0]] and threads[0] != get_ident()
    a.set_project("another")
    release.set()
    qtbot.wait(100)
    assert not a.history and not a.current


def test_fragments_and_pause(assistant, qtbot, record_property):
    a = assistant
    a.prefs = replace(a.prefs, hourly=1)
    start = monotonic()
    a.feed("Che, Here, cuánto es")
    a.feed("20 + 3?")
    qtbot.waitUntil(lambda: bool(a.history))
    record_property("urgent_ms", round((monotonic() - start) * 1000))
    assert "23" in a.history[0].body
    a.pause(True)
    a.feed("¿Cuánto es 5 + 2?")
    a.pause(False)
    a.feed("¿Cuánto es 10 + 2?")
    qtbot.waitUntil(lambda: not a.work)
    assert len(a.history) == 1 and not a.current


def test_pause_drops_wake_and_preserves_list(assistant, qtbot):
    a = assistant
    a.feed("Hay que revisar.")
    a.feed("Che Here!")
    qtbot.waitUntil(lambda: len(a.history) == 2)
    a.pause(True)
    a.pause(False)
    a.feed("Mensaje sintético.")
    a.feed("Hay que confirmar.")
    qtbot.waitUntil(lambda: not a.work)
    assert len(a.history) == 2
    assert "revisar" in a.current.body and "confirmar" in a.current.body


def test_budget_counts_one_queued_list(assistant, qtbot):
    a = assistant
    a.prefs = replace(a.prefs, hourly=2)
    a.feed("¿Cuánto es 2 + 4?")
    qtbot.waitUntil(lambda: bool(a.current))
    a.bubble.pin.click()
    for i in range(5):
        a.feed(f"Hay que revisar el plano {i}.")
    qtbot.waitUntil(lambda: not a.work)
    assert len(a.waiting) == 1 and "plano 4" in a.waiting[0].body
