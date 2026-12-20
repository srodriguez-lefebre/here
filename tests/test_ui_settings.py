"""Exercise explicit diagnostic export through Settings in the production GUI."""

import json
import re
from zipfile import ZipFile

import pytest
from here.application.composition import RootAdmission
from here.application.diagnostics_export import DiagnosticsExport
from here.config.paths import configuration_paths
from here.config.preferences import PreferencesService
from here.logging_setup import configure_logging
from here.ui.gui import create_production_desktop
from loguru import logger
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QFileDialog,
    QLabel,
    QListWidget,
    QMessageBox,
    QPlainTextEdit,
    QTextEdit,
)

pytestmark = pytest.mark.usefixtures("owned_desktops")


def _activate(qtbot, name: str) -> None:
    matching_buttons = []
    matching_actions = []
    modal = QApplication.activeModalWidget()
    for widget in QApplication.allWidgets():
        if not widget.isVisible() or (modal is not None and widget.window() is not modal):
            continue
        if isinstance(widget, QAbstractButton) and widget.isEnabled():
            if re.search(name, widget.text().replace("&", ""), re.I):
                matching_buttons.append(widget)
        for action in widget.findChildren(QAction):
            if action.isEnabled() and action.isVisible():
                if re.search(name, action.text().replace("&", ""), re.I):
                    matching_actions.append(action)

    if matching_buttons:
        assert len(matching_buttons) == 1
        qtbot.mouseClick(matching_buttons[0], Qt.MouseButton.LeftButton)
    else:
        unique_actions = list(dict.fromkeys(matching_actions))
        assert len(unique_actions) == 1, f"Expected one reachable action matching {name!r}"
        unique_actions[0].trigger()


def _visible_labels() -> str:
    fragments = []
    for widget in QApplication.allWidgets():
        if not widget.isVisible():
            continue
        if isinstance(widget, QLabel):
            fragments.append(widget.text())
        elif isinstance(widget, QMessageBox):
            fragments.extend((widget.text(), widget.informativeText()))
        elif isinstance(widget, QListWidget):
            fragments.extend(widget.item(row).text() for row in range(widget.count()))
        elif isinstance(widget, (QPlainTextEdit, QTextEdit)):
            fragments.append(widget.toPlainText())
        if widget.isWindow():
            fragments.append(widget.windowTitle())
    return "\n".join(fragments)


def _isolate_settings(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HERE_ENV_FILE", str(tmp_path / "absent.env"))
    monkeypatch.setenv("HERE_SETTINGS_FILE", str(tmp_path / "visual.ini"))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    def forbidden(*_args, **_kwargs):
        pytest.fail("Settings attempted provider or network work")

    monkeypatch.setattr("socket.socket.connect", forbidden)
    monkeypatch.setattr("here.transcription.client.OpenAI", forbidden)


def test_settings_diagnostic_preview_cancels_or_publishes_exact_approved_members(
    monkeypatch, tmp_path, qtbot
):
    root = tmp_path / "synthetic library"
    sessions = root / "sessions"
    sessions.mkdir(parents=True)
    (sessions / "transcript.txt").write_text("SYNTHETIC_PRIVATE_TRANSCRIPT", encoding="utf-8")
    (root / ".env").write_text("OPENAI_API_KEY=SYNTHETIC_PRIVATE_KEY\n", encoding="utf-8")
    monkeypatch.setenv("HERE_DATA_DIR", str(root))
    monkeypatch.setenv("TRANSCRIPTIONS_DIR", str(sessions))
    _isolate_settings(monkeypatch, tmp_path)
    PreferencesService().update(accent="#19aa75")

    monkeypatch.setattr(logger, "_core", type(logger._core)())
    try:
        configure_logging(root)
        logger.bind(stage="diagnostics_export").info("SYNTHETIC_PRIVATE_LOG_MESSAGE")
        logger.complete()
    finally:
        logger.remove()

    approved_members = set(DiagnosticsExport(root).describe())
    assert approved_members == {"diagnostics.json", "logs/here.log"}
    destination = tmp_path / "explicit-diagnostic.zip"
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", lambda *_args, **_kwargs: (str(destination), "")
    )

    desktop = create_production_desktop()
    desktop.show()
    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    assert not list(tmp_path.rglob("*.zip"))
    _activate(qtbot, r"^(ajustes|settings)(…|\.\.\.)?$")
    assert not list(tmp_path.rglob("*.zip"))

    def open_export_preview():
        _activate(qtbot, r"^(exportar diagn[oó]stico|export diagnostics)(…|\.\.\.)?$")
        qtbot.waitUntil(lambda: all(member in _visible_labels() for member in approved_members))
        display = _visible_labels()
        assert "transcript.txt" not in display
        assert "SYNTHETIC_PRIVATE_KEY" not in display
        assert not list(tmp_path.rglob("*.zip"))

    open_export_preview()
    _activate(qtbot, r"^(cancelar|cancel|no)$")
    qtbot.waitUntil(lambda: not all(member in _visible_labels() for member in approved_members))
    assert not list(tmp_path.rglob("*.zip"))

    open_export_preview()
    _activate(qtbot, r"^(confirmar|guardar|exportar|save|export|yes|s[ií])$")
    qtbot.waitUntil(destination.is_file)
    assert list(tmp_path.rglob("*.zip")) == [destination]
    with ZipFile(destination) as archive:
        assert set(archive.namelist()) == approved_members
        assert len(archive.namelist()) == len(approved_members)
        payload = b"".join(archive.read(member) for member in archive.namelist())
        assert json.loads(archive.read("diagnostics.json"))["data_dir"] == str(root)
    for private in (
        b"SYNTHETIC_PRIVATE_TRANSCRIPT",
        b"SYNTHETIC_PRIVATE_KEY",
        b"SYNTHETIC_PRIVATE_LOG_MESSAGE",
        b"#19aa75",
    ):
        assert private not in payload


@pytest.mark.parametrize("cutover", ["before-preview", "after-preview"])
def test_settings_refuses_diagnostic_for_previous_library(monkeypatch, tmp_path, qtbot, cutover):
    _isolate_settings(monkeypatch, tmp_path)
    monkeypatch.delenv("HERE_DATA_DIR", raising=False)
    monkeypatch.delenv("TRANSCRIPTIONS_DIR", raising=False)
    source = tmp_path / "previous library"
    target = tmp_path / "selected library"
    source.mkdir()
    target.mkdir()
    prefs = PreferencesService()
    current = prefs.update(data_dir=source)
    assert configuration_paths().data_dir == source

    destination = tmp_path / "previous-library-diagnostic.zip"
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", lambda *_args, **_kwargs: (str(destination), "")
    )
    desktop = create_production_desktop()
    desktop.show()
    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    _activate(qtbot, r"^(ajustes|settings)(…|\.\.\.)?$")

    def preview():
        _activate(qtbot, r"^(exportar diagn[oó]stico|export diagnostics)(…|\.\.\.)?$")

    if cutover == "after-preview":
        preview()
        qtbot.waitUntil(lambda: "diagnostics.json" in _visible_labels() and not desktop.jobs.busy)

    with RootAdmission().relocation(source, target):
        prefs.activate_library(target, source / ".env", expected=current)
    assert configuration_paths().data_dir == target

    if cutover == "after-preview":
        _activate(qtbot, r"^(confirmar|guardar|exportar|save|export|yes|s[ií])$")
    else:
        preview()

    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    assert not list(tmp_path.rglob("*.zip")), "Only the current library may publish a diagnostic"
    assert "diagnostics.json" not in _visible_labels(), "Do not expose a stale preview"
