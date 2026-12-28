"""Synthetic GUI flow with no device, library or network."""

import json
import os
import re
from dataclasses import asdict, replace
from pathlib import Path
from threading import Event, get_ident
from time import monotonic

import pytest
from here.intelligence.assistant_types import Preferences
from here.ui.assistant_dialog import AssistantDialog
from here.ui.assistant_halo import HaloAssistant
from here.ui.assistant_preferences import load, project_file, save
from here.ui.theme import ChoiceBox
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QCheckBox, QLabel, QSlider, QTabWidget, QWidget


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
        a.bubble.pin.trigger()
        assert not a.bubble.expiry.isActive()
        a.feed("El monitor cuesta 140 USD.")
        qtbot.waitUntil(lambda: len(a.history) == 2)
        assert a.current.category == "tasks"
        a.bubble.yes.trigger()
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
            a.bubble.source.trigger()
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


def test_hourly_slider_shows_keyboard_changes_and_saves_for_project(assistant, qtbot, tmp_path):
    prefs = replace(assistant.prefs, hourly=37, requests=9, categories=("dates", "prices"))
    dialog = AssistantDialog(assistant.host, prefs, [], assistant._source, assistant._vote)
    qtbot.addWidget(dialog)
    dialog.show()
    slider = dialog.hourly
    assert isinstance(slider, QSlider) and slider.isVisible()
    assert slider.orientation() == Qt.Orientation.Horizontal
    assert (slider.minimum(), slider.maximum()) == (1, 60)
    assert slider.accessibleName() == "Tarjetas por hora"
    assert slider.focusPolicy() != Qt.FocusPolicy.NoFocus

    def check_value(value):
        assert slider.value() == value
        assert any(
            label.isVisible() and re.search(rf"\b{value}\b", label.text())
            for label in dialog.findChildren(QLabel)
        )

    check_value(37)
    for key, value in [(Qt.Key.Key_Home, 1), (Qt.Key.Key_End, 60), (Qt.Key.Key_Left, 59)]:
        qtbot.keyClick(slider, key)
        check_value(value)
    path = project_file(tmp_path, "demo")
    assert save(path, dialog.preferences())
    assert load(path) == replace(prefs, hourly=59)


def test_single_reading_time_selector_round_trips_each_preset(assistant, qtbot, tmp_path):
    prefs = replace(assistant.prefs, categories=("dates",))
    dialog = AssistantDialog(assistant.host, prefs, [], assistant._source, assistant._vote)
    qtbot.addWidget(dialog)
    dialog.show()
    reading = dialog.reading
    assert isinstance(reading, ChoiceBox) and reading.isVisible()
    assert reading.accessibleName() == "Tiempo de lectura"
    assert reading.currentText() == "Medio (base 6 s)"
    assert [reading.itemText(i) for i in range(reading.count())] == [
        "Corto (base 4 s)",
        "Medio (base 6 s)",
        "Largo (base 10 s)",
    ]
    labels = {label.text() for label in dialog.findChildren(QLabel)}
    assert "Tiempo de lectura" in labels
    assert not labels.intersection({"Duración base", "Mensajes largos", "Tiempo extra"})
    assert dialog.findChildren(QSlider) == [dialog.hourly]
    for index, preset in enumerate(("short", "medium", "long")):
        reading.setCurrentIndex(index)
        path = project_file(tmp_path, "demo")
        assert save(path, dialog.preferences())
        assert load(path) == replace(prefs, reading_time=preset)
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["reading_time"] == preset
        assert "duration_seconds" not in data and "reading_multiplier" not in data


def test_paired_topics_preserve_partial_legacy_selections_until_edited(assistant, qtbot):
    prefs = replace(assistant.prefs, web=True, categories=("calculation", "tasks", "search"))
    dialog = AssistantDialog(assistant.host, prefs, [], assistant._source, assistant._vote)
    qtbot.addWidget(dialog)
    assert dialog.preferences() == prefs
    dialog.advanced_toggle.click()
    boxes = {box.text(): box for box in dialog.advanced_panel.findChildren(QCheckBox)}
    for title in ("Cálculos y conversiones", "Pendientes y decisiones", "Búsquedas y conceptos"):
        assert boxes[title].checkState() == Qt.CheckState.PartiallyChecked
        boxes[title].click()
    assert dialog.preferences().categories == (
        "calculation",
        "conversion",
        "tasks",
        "decisions",
        "concepts",
        "search",
    )
    boxes["Búsquedas y conceptos"].click()
    assert not dialog.web.isChecked()


@pytest.mark.parametrize("legacy", [37, 61, 95, 120])
def test_legacy_hourly_limit_preserves_other_project_preferences(tmp_path, legacy):
    expected = Preferences(
        enabled=True,
        wake="Halo",
        city="Rosario",
        web=True,
        ai=False,
        categories=("calculation", "weather"),
        intensity=2,
        hourly=min(legacy, 60),
        requests=7,
    )
    path = project_file(tmp_path, "legacy")
    data = asdict(expected)
    data.pop("meeting_context")
    data.pop("reading_time", None)
    data.pop("duration_seconds", None)
    data.pop("reading_multiplier", None)
    data["hourly"] = legacy
    path.write_text(json.dumps(data), encoding="utf-8")
    assert load(path) == expected
    assert load(path).reading_time == "medium"


@pytest.mark.parametrize(
    "seconds,scale,expected",
    [
        (3, 2, "short"),
        (5, 1, "short"),
        (6, 1.5, "medium"),
        (10, 0, "medium"),
        (11, 1, "long"),
        (30, 0, "long"),
    ],
)
def test_previous_reading_controls_migrate_without_changing_consent(
    tmp_path, seconds, scale, expected
):
    path = project_file(tmp_path, "previous")
    original = Preferences(enabled=True, ai=False, web=True, hourly=37, requests=7, city="Salto")
    data = asdict(original)
    data.pop("meeting_context")
    data.pop("reading_time", None)
    data.update(duration_seconds=seconds, reading_multiplier=scale)
    path.write_text(json.dumps(data), encoding="utf-8")
    assert load(path) == replace(original, reading_time=expected)


@pytest.mark.parametrize(
    "fields",
    [
        dict(duration_seconds=2, reading_multiplier=1),
        dict(duration_seconds=31, reading_multiplier=1),
        dict(duration_seconds=8.5, reading_multiplier=1),
        dict(duration_seconds=8, reading_multiplier=True),
        dict(duration_seconds=8, reading_multiplier=2.5),
        dict(duration_seconds=8),
        dict(reading_multiplier=1),
        dict(duration_seconds=8, reading_multiplier=1, reading_time="medium"),
        dict(duration_seconds=8, reading_multiplier=1, meeting_context=True),
        dict(duration_seconds=8, reading_time="medium"),
        dict(reading_time=True),
        dict(reading_time="faster"),
        dict(reading_time=["short"]),
        dict(reading_time="long", hourly=61),
        dict(hourly=121),
    ],
)
def test_invalid_display_preferences_do_not_restore_consent(tmp_path, fields):
    path = project_file(tmp_path, "invalid")
    data = asdict(Preferences(enabled=True, web=True, ai=True))
    for field in ("duration_seconds", "reading_multiplier", "reading_time", "meeting_context"):
        data.pop(field, None)
    data.update(fields)
    path.write_text(json.dumps(data), encoding="utf-8")
    assert load(path) == Preferences()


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
    qtbot.waitUntil(lambda: bool(a.current))
    assert a.current.title == "Cupo horario alcanzado"
    assert not a.history
    assert threads == [threads[0]] and threads[0] != get_ident()
    a.set_project("another")
    release.set()
    qtbot.wait(100)
    assert not a.history and not a.current


def test_passive_lookup_deduplicates_direct_repeat_and_respects_cooldown(
    assistant, qtbot, monkeypatch
):
    a = assistant
    a.prefs = replace(a.prefs, web=True, intensity=1, requests=2)
    calls = []

    def fake(card, prefs, cancelled):
        calls.append((card.category, card.urgent))
        return replace(card, body="Simulado")

    monkeypatch.setattr("here.ui.assistant_halo._lookup", fake)
    for text in (
        "No sé cuál es la distancia entre Tacuarembó y Montevideo.",
        "¿Cuál es la distancia entre Tacuarembó y Montevideo?",
        "Para seguir trabajando habría que saber cuál es la composición del agua.",
    ):
        a.feed(text)
        qtbot.waitUntil(lambda: not a.work and not a.pending)
        assert calls == [("search", False)]
        assert a.current and a.current.body == "Simulado"

    a.feed("¿Cuál es la composición del agua?")
    qtbot.waitUntil(lambda: not a.work and not a.pending)
    assert calls == [("search", False), ("concepts", True)]
    assert a.current and a.current.category == "concepts"


def test_failed_passive_distance_stays_quiet_and_counts_toward_budget(
    assistant, qtbot, monkeypatch
):
    a = assistant
    a.prefs = replace(a.prefs, web=True, intensity=2, requests=1)
    calls = []

    def fake(card, prefs, cancelled):
        calls.append(card.category)
        return None

    monkeypatch.setattr("here.ui.assistant_halo._lookup", fake)
    for cities in ("Tacuarembó y Montevideo", "Salto y Paysandú"):
        a.feed(f"No sé cuál es la distancia entre {cities}.")
        qtbot.waitUntil(lambda: not a.work and not a.pending)
        assert calls == ["search"]
        if cities.startswith("Salto"):
            assert a.current and a.current.title == "Cupo horario alcanzado"
            assert not a.history
            a._action("close")
        else:
            assert not a.current and not a.history and not a.bubble.isVisible()

    for cities, reason in (
        ("Tacuarembó y Montevideo", "No pude verificar"),
        ("Salto y Paysandú", "Sin consulta disponible"),
    ):
        a.feed(f"Here, ¿Cuál es la distancia entre {cities}?")
        qtbot.waitUntil(lambda: not a.work and not a.pending)
        assert a.current and a.current.body.startswith(reason)
        assert calls == ["search"]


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
    a.feed("Tarea: revisar.")
    a.feed("Che Here!")
    qtbot.waitUntil(lambda: len(a.history) == 2)
    a.pause(True)
    a.pause(False)
    a.feed("Mensaje sintético.")
    a.feed("Tarea: confirmar.")
    qtbot.waitUntil(lambda: not a.work)
    assert len(a.history) == 2
    assert "revisar" in a.current.body and "confirmar" in a.current.body


def test_budget_counts_one_queued_list(assistant, qtbot):
    a = assistant
    a.prefs = replace(a.prefs, hourly=2)
    a.feed("¿Cuánto es 2 + 4?")
    qtbot.waitUntil(lambda: bool(a.current))
    a.bubble.pin.trigger()
    for i in range(5):
        a.feed(f"Pendiente: revisar el plano {i}.")
    qtbot.waitUntil(lambda: not a.work)
    assert len(a.waiting) == 1 and "plano 4" in a.waiting[0].body


def test_empty_context_clears_history_votes_and_open_dialog(assistant, qtbot):
    a = assistant
    a.set_context(
        [dict(meeting_id="m", title="Old", text="El monitor sale 100 USD.", started_at="1")]
    )
    a.feed("El monitor sale 150 USD.")
    qtbot.waitUntil(lambda: bool(a.current))
    a._action("yes")
    assert a.history[0].feedback == 1
    a.feed("Tarea: revisar.")
    qtbot.waitUntil(lambda: len(a.history) == 2)
    dismissed = []

    def erase():
        dialog = QApplication.activeModalWidget()
        assert isinstance(dialog, AssistantDialog)
        a.set_context([])
        dismissed.append(not dialog.isVisible())
        dialog.reject()

    QTimer.singleShot(10, erase)
    a.configure()
    assert dismissed == [True]
    assert not a.history and not a.current and not a.bubble.content.text()
    for i in range(4):
        a.set_project(str(i))
        a.set_context(
            [dict(meeting_id="old", title="Old", text="El monitor sale 100 USD.", started_at="1")]
        )
        a.set_context([])
    a.prefs = Preferences(enabled=True)
    a.feed("El monitor sale 200 USD.")
    qtbot.waitUntil(lambda: not a.work)
    assert not a.history


def test_recall_and_completion_refresh_group(assistant, qtbot):
    a = assistant
    a.feed("Hay que enviar el presupuesto")
    a.feed("Hay que revisar el plano")
    a.feed("¿Qué nos queda pendiente?")
    qtbot.waitUntil(lambda: not a.work)
    assert a.current.category == "tasks" and "plano" in a.current.body
    assert "queda pendiente" not in a.current.body
    a._action("close")
    a.feed("¿Qué falta cerrar esta reunión?")
    qtbot.waitUntil(lambda: not a.work)
    assert a.current and "presupuesto" in a.current.body
    a.feed("Ya revisé el plano.")
    qtbot.waitUntil(lambda: not a.work)
    assert "plano" not in a.current.body and "presupuesto" in a.current.body


def test_explicit_followup_promotes_once_and_skip_suppresses_search(assistant, qtbot, monkeypatch):
    a = assistant
    calls = []

    def fake(card, prefs, cancelled):
        calls.append(card.query)
        return replace(card, body="Concepto simulado")

    monkeypatch.setattr("here.ui.assistant_halo._lookup", fake)
    a.prefs = replace(a.prefs, web=True)
    a.feed("¿Cuánto es tres por cinco?")
    qtbot.waitUntil(lambda: bool(a.current))
    prompt = "Dicen que hay algo del botón de arrepentimiento que estaría bueno saber."
    a.feed(prompt)
    qtbot.waitUntil(lambda: bool(a.waiting))
    a.feed("Here, averiguame esto.")
    qtbot.waitUntil(lambda: a.current.body == "Concepto simulado")
    a._action("close")
    assert not a.current
    a.feed("Here, averiguame esto.")
    qtbot.waitUntil(lambda: bool(a.current))
    a._action("skip")
    a.set_context([])
    a.feed(prompt)
    a.feed("Here, averiguame esto.")
    qtbot.waitUntil(lambda: not a.work and not a.pending)
    assert not a.current and calls == ["botón de arrepentimiento"]


@pytest.mark.parametrize("lead", ["Here", "Che, Here, buscame", "averiguá", "Che, Here, cuánto es"])
def test_bare_lead_waits_for_continuation(assistant, lead):
    assistant.feed(lead)
    assert assistant.stable.interval() == 1500
    assistant.feed("tres por cinco?")
    assert len(assistant.work) == 1


def test_budget_notice_respects_pinned_card(assistant, qtbot):
    assistant.prefs = replace(assistant.prefs, web=True, requests=1)
    assistant.feed("¿Cuánto es 4 + 5?")
    qtbot.waitUntil(lambda: bool(assistant.current))
    assistant.bubble.pin.setChecked(True)
    assistant.limits["demo"][1].append(monotonic())
    assistant.feed("¿Qué es el sol?")
    qtbot.waitUntil(lambda: not assistant.work)
    assert assistant.current.category == "calculation"
    assistant._action("close")
    assert assistant.current.title == "Cupo horario alcanzado"
    assert len(assistant.history) == assistant.telemetry_snapshot()["cards_shown"] == 1


def test_dismissed_queue_does_not_consume_notice(assistant, qtbot):
    assistant.prefs = replace(assistant.prefs, web=True, requests=1)
    assistant.feed("¿Cuánto es 4 + 5?")
    qtbot.waitUntil(lambda: bool(assistant.current))
    assistant.bubble.pin.setChecked(True)
    assistant.limits["demo"][1].append(monotonic())
    assistant.feed("¿Qué es el sol?")
    assistant.feed("¿Qué es la luna?")
    qtbot.waitUntil(lambda: not assistant.work)
    assert len(assistant.waiting) == 1
    assistant.pause(True)
    assistant.pause(False)
    assistant.feed("¿Qué es el sol?")
    qtbot.waitUntil(lambda: not assistant.work)
    assert assistant.current and assistant.current.title == "Cupo horario alcanzado"
