"""Project permissions and ephemeral Halo diagnostics."""

from here.intelligence.assistant_types import Preferences
from here.ui.assistant_dialog import AssistantDialog
from here.ui.dev_logs import HaloLogDialog
from PySide6.QtWidgets import QTabWidget, QWidget


def test_conversation_permission_and_request_limit(qtbot):
    host = QWidget()
    qtbot.addWidget(host)
    prefs = Preferences(ai=True, conversation_context=True, intensity=2, requests=600)
    dialog = AssistantDialog(host, prefs, [], lambda card: None, lambda card, value: None)
    assert dialog.level.currentText() == "Súper activa"
    assert dialog.preferences() == prefs
    assert (dialog.requests.minimum(), dialog.requests.maximum()) == (0, 600)
    dialog.ai.setChecked(False)
    assert not dialog.conversation_context.isEnabled()
    assert not dialog.preferences().conversation_context
    dialog.ai.setChecked(True)
    assert dialog.conversation_context.isEnabled()
    assert not dialog.conversation_context.isChecked()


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
