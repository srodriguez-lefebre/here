"""Project permissions and ephemeral Halo diagnostics."""

from here.config import paths
from here.intelligence.assistant_types import Preferences
from here.ui import assistant_halo
from here.ui.assistant_dialog import AssistantDialog
from here.ui.dev_logs import HaloLogDialog
from here.ui.fake_controller import FakeApplicationController
from PySide6.QtWidgets import QTabWidget, QWidget
from test_assistant_flow import assistant as assistant
from test_here_desktop_integration import workspace as workspace


def test_timing_starts_only_with_live_partial_after_context_load(workspace, qtbot, monkeypatch):
    _, _, show = workspace
    desktop, _ = show(FakeApplicationController(), "realtime")
    session, halo = desktop._assistance, desktop.assistant
    assert session and halo
    monkeypatch.setattr(paths, "is_development", lambda: True)
    clock = [100.0]
    monkeypatch.setattr(assistant_halo, "monotonic", lambda: clock[0])
    halo.begin()
    session.active = True
    session.loading = 42
    session.transcript("512", False)
    clock[0] += 1
    session.transcript("512 por 500.", True)
    session._finished(42, "assistant-context", [], None)
    qtbot.waitUntil(lambda: not halo.work)
    session.transcript("512 por 500. ¿qué", False)
    clock[0] += 0.25
    session.transcript("512 por 500. ¿qué hora", False)
    clock[0] += 0.25
    session.transcript("512 por 500. ¿qué hora es?", True)
    qtbot.waitUntil(lambda: not halo.work)
    assert [row["stt_ms"] for row in halo.telemetry_snapshot()["timings"]] == [None, 500]


def test_conversation_permission_and_request_limit(qtbot):
    host = QWidget()
    qtbot.addWidget(host)
    prefs = Preferences(
        enabled=True, ai=True, web=True, conversation_context=True, intensity=2, requests=600
    )
    dialog = AssistantDialog(host, prefs, [], lambda card: None, lambda card, value: None)
    assert dialog.level.currentText() == "Súper activa"
    assert dialog.preferences() == prefs
    preset = dialog.request_preset
    assert [preset.itemData(i) for i in range(preset.count())] == [0, 30, 120, 360, 600]
    dialog.ai.setChecked(False)
    assert not dialog.conversation_context.isEnabled()
    assert not dialog.preferences().conversation_context
    dialog.ai.setChecked(True)
    assert dialog.conversation_context.isEnabled()
    assert dialog.conversation_context.isChecked()


def test_session_refresh_is_independent_of_disk(qtbot, tmp_path, monkeypatch):
    monkeypatch.setattr("here.ui.dev_logs.get_data_dir", lambda: tmp_path)
    host = QWidget()
    qtbot.addWidget(host)
    snapshot = {"requests_used": 3, "requests_limit": 7, "trace": [{"excerpt": "Nácar"}]}
    dialog = HaloLogDialog(host, lambda: snapshot)
    tabs = dialog.findChild(QTabWidget)
    assert tabs is not None
    assert [tabs.tabText(i) for i in range(tabs.count())] == [
        "Eventos (disco)",
        "Sesión actual (memoria)",
        "Tiempos (pipeline)",
    ]
    dialog.reading = True
    dialog.refresh()
    assert "Cupo 3/7" in dialog.kpis.text()
    assert "(solo tokens)" in dialog.kpis.text()
    item = dialog.trace_table.item(0, 1)
    assert item is not None and item.text() == "Nácar"
    assert dialog.table.rowCount() == 0
    snapshot["trace"] = []
    dialog.refresh()
    assert dialog.trace_table.rowCount() == 0


def test_proactive_cadence_and_context(qtbot, tmp_path, monkeypatch):
    from here.intelligence.assistant_types import READING_SECONDS, Card
    from here.ui import assistant_halo

    host = QWidget()
    qtbot.addWidget(host)
    halo = assistant_halo.HaloAssistant(host, host, tmp_path)
    monkeypatch.setattr(assistant_halo, "monotonic", lambda: 1000.0)
    try:
        halo.set_project("demo")
        halo.begin()
        for level, delay in enumerate((120, 45, 0)):
            halo.prefs = Preferences(enabled=True, intensity=level)
            halo.last = 1000 - delay
            assert halo._available(Card("questions", "Dato", "Resultado"))
            if delay:
                halo.last += 1
                assert not halo._available(Card("questions", "Dato", "Resultado"))
                assert halo._available(Card("calculation", "Cuenta", "42", urgent=True))
        assert READING_SECONDS == dict(short=4, medium=6, long=10)
        assert halo._recent_turns.maxlen == 24
    finally:
        halo.shutdown()


def test_silent_task_update_refreshes_only_open_list(assistant, qtbot, monkeypatch):
    monkeypatch.setattr(paths, "is_development", lambda: True)

    def speak(text):
        assistant.feed(text)
        qtbot.waitUntil(lambda: not assistant.work)

    speak("Hay que enviar el contrato.")
    assert not assistant.current
    speak("¿Qué pendientes quedan?")
    assert "contrato" in assistant.current.body
    speak("Hay que pedir el presupuesto.")
    assert "presupuesto" in assistant.current.body
    assert assistant.history[-1] == assistant.current
    assert assistant.current._timing is None
    assert assistant.telemetry_snapshot()["cards_shown"] == 1
    assert assistant.contributions("demo")[0]["trigger"] == "¿Qué pendientes quedan?"
    assistant._action("close")
    speak("Tenemos que llamar al taller.")
    assert not assistant.current
