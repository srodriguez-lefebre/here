"""Development-only timing panel and the production desktop boundary."""

import pytest
from here.config import paths
from here.ui.contract import ApplicationUiAdapter
from here.ui.dev_logs import HaloLogDialog
from here.ui.fake_controller import FakeApplicationController
from here.ui.main_window import MainWindow
from here.ui.preferences import VisualPreferences
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QLabel, QPushButton, QTableWidgetItem, QTabWidget, QWidget


def _text(item: QTableWidgetItem | None) -> str:
    assert item is not None
    return item.text()


def test_dialog_redacts_unfiltered_fragment_in_cells_and_tooltips(qtbot, tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "_development_root", tmp_path)
    host = QWidget()
    qtbot.addWidget(host)
    secret = "Abrí [::1]:8000/caja/ZXQ."
    dialog = HaloLogDialog(host)
    entries = [{"excerpt": secret}, {"excerpt": "41.52"}]
    dialog._refresh_session({"trace": entries, "timings": entries})
    for table in (dialog.trace_table, dialog.timings_table):
        item = table.item(0, 1)
        assert item is not None and item.text() == "[privado]"
        assert "ZXQ" not in item.toolTip()
        assert _text(table.item(1, 1)) == "41.52"


@pytest.mark.parametrize("development", [False, True])
def test_main_window_only_creates_diagnostics_in_dev(qtbot, tmp_path, monkeypatch, development):
    monkeypatch.setenv("HERE_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(paths, "_development_root", tmp_path if development else None)
    assert paths.is_development() is development
    settings = QSettings(str(tmp_path / "ui.ini"), QSettings.Format.IniFormat)
    controller = ApplicationUiAdapter(FakeApplicationController(), tmp_path)
    window = MainWindow(controller, VisualPreferences(settings))
    qtbot.addWidget(window)
    assert (window.findChild(QPushButton, "devLogs") is not None) is development
    if development:
        assert isinstance(window.dev_logs, HaloLogDialog)
    else:
        assert window.dev_logs is None and window.findChild(HaloLogDialog) is None


def test_pipeline_panel_renders_timings_and_clears_fragments_on_hide(qtbot, tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "_development_root", tmp_path)
    host = QWidget()
    qtbot.addWidget(host)
    entry = {
        "time": "13:34:56",
        "excerpt": "512 por 500",
        "path": "Local",
        "breakdown": "STT 420 ms · Espera 0 ms · Local 1 ms · UI 4 ms",
        "total": "5 ms",
    }
    snapshot = dict(
        avg_local_ms=5.0,
        avg_direct_ai_ms=None,
        avg_web_ms=870.0,
        avg_stt_ms=420.0,
        timings=[entry],
    )
    dialog = HaloLogDialog(host, lambda: snapshot)
    dialog.reading = True  # Keep the disk reader out of the synchronous session refresh.
    dialog.show()
    tabs = dialog.findChild(QTabWidget)
    assert tabs is not None and tabs.count() == 3 and tabs.tabText(2) == "Tiempos (pipeline)"
    tabs.setCurrentIndex(2)
    assert any(
        label.text() == "Solo en memoria de esta sesión · nunca se guarda en disco"
        for label in tabs.currentWidget().findChildren(QLabel)
    )
    assert "Promedios · Local 5 ms · Directo IA — · Web 870 ms · STT 420 ms" in dialog.kpis.text()
    table = dialog.timings_table
    assert table.rowCount() == 1
    assert [_text(table.horizontalHeaderItem(i)) for i in range(table.columnCount())] == [
        "Hora",
        "Fragmento",
        "Camino",
        "Etapas",
        "Total",
    ]
    assert [_text(table.item(0, i)) for i in range(5)] == list(entry.values())
    dialog.render_events(
        [
            dict(
                event="pipeline_timing",
                level="INFO",
                time_utc="2026-12-25T16:34:56Z",
                mode="local",
                stt_ms=420,
                local_ms=1,
                ui_ms=4,
                total_ms=5,
                elapsed_seconds=0.005,
            )
        ]
    )
    assert _text(dialog.table.item(0, 2)) == "Tiempos del flujo"
    detail = _text(dialog.table.item(0, 3))
    assert "STT 420 ms" in detail and "Local 1 ms" in detail and "UI 4 ms" in detail
    assert "Web" not in detail and "Compact" not in detail
    dialog.hide()
    assert table.rowCount() == 0
