"""Verify the startup preference through the actual settings editor."""

import sys
from pathlib import Path

from here.config.preferences import PreferencesService
from here.ui.preferences_editor import PreferencesEditor
from here.windows_startup import StartupRegistration
from PySide6.QtWidgets import QCheckBox, QLabel, QPushButton, QVBoxLayout, QWidget
from test_ui_settings import _isolate_settings


def _editor(qtbot):
    window = QWidget()
    qtbot.addWidget(window)
    layout = QVBoxLayout(window)
    editor = PreferencesEditor(window)
    layout.addWidget(editor)
    window.show()
    return window, editor


def _startup_option(editor):
    options = [
        box
        for box in editor.findChildren(QCheckBox)
        if box.isVisible()
        and ("windows" in box.text().casefold() or "sesión" in box.text().casefold())
    ]
    assert len(options) == 1, "Ajustes debe mostrar el inicio de sesión opcional"
    return options[0]


def _save(editor):
    [button] = [
        button
        for button in editor.findChildren(QPushButton)
        if button.isVisible() and button.text() == "Guardar y cerrar"
    ]
    button.click()


def test_frozen_startup_preference_enables_and_removes_registration(monkeypatch, tmp_path, qtbot):
    _isolate_settings(monkeypatch, tmp_path)
    service = PreferencesService()
    original = service.update(accent="#1379ac")
    executable = tmp_path / "Here Desktop" / "here.exe"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(executable))
    registration = []
    calls = []

    def enable(_self, path):
        calls.append(("enable", Path(path)))
        registration[:] = [path]

    def disable(_self):
        calls.append(("disable",))
        registration.clear()

    monkeypatch.setattr(StartupRegistration, "enable", enable)
    monkeypatch.setattr(StartupRegistration, "disable", disable)
    monkeypatch.setattr(StartupRegistration, "is_enabled", lambda _self: bool(registration))

    window, editor = _editor(qtbot)
    option = _startup_option(editor)
    assert not option.isChecked()
    assert calls == []
    option.setChecked(True)
    assert calls == [] and service.load() == original

    _save(editor)
    assert calls == [("enable", executable)]
    assert service.load() == original.model_copy(update={"launch_at_login": True})
    reopened, reloaded_editor = _editor(qtbot)
    assert _startup_option(reloaded_editor).isChecked()

    option.setChecked(False)
    _save(editor)
    assert calls == [("enable", executable), ("disable",)]
    assert service.load() == original


def test_development_settings_explain_startup_refusal(monkeypatch, tmp_path, qtbot):
    _isolate_settings(monkeypatch, tmp_path)
    service = PreferencesService()
    original = service.update(accent="#1379ac")
    monkeypatch.setattr(sys, "frozen", False, raising=False)

    window, editor = _editor(qtbot)
    option = _startup_option(editor)
    if option.isEnabled():
        option.setChecked(True)
        _save(editor)
    explanation = " ".join(
        [option.toolTip(), *(label.text() for label in editor.findChildren(QLabel))]
    )
    assert "empaquetad" in explanation.casefold()
    assert service.load() == original


def test_settings_shows_and_can_opt_out_of_existing_windows_entry(monkeypatch, tmp_path, qtbot):
    _isolate_settings(monkeypatch, tmp_path)
    service = PreferencesService()
    service.update(accent="#1379ac")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    calls = []
    monkeypatch.setattr(StartupRegistration, "is_enabled", lambda _self: not calls)
    monkeypatch.setattr(StartupRegistration, "disable", lambda _self: calls.append("disable"))

    window, editor = _editor(qtbot)
    option = _startup_option(editor)
    assert option.isChecked()
    _save(editor)
    assert calls == []
    option.setChecked(False)
    _save(editor)
    assert calls == ["disable"]
    assert not service.load().launch_at_login


def test_unwritable_settings_leave_existing_windows_command_in_place(monkeypatch, tmp_path, qtbot):
    _isolate_settings(monkeypatch, tmp_path)
    service = PreferencesService()
    original = service.update(launch_at_login=True)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    prior_command = str(tmp_path / "Previous Here" / "here.exe")
    registration = [prior_command]
    monkeypatch.setattr(StartupRegistration, "is_enabled", lambda _self: bool(registration))
    monkeypatch.setattr(StartupRegistration, "disable", lambda _self: registration.clear())
    monkeypatch.setattr(
        StartupRegistration, "enable", lambda _self, path: registration.append(str(path))
    )

    def reject_settings_write(_self, **_changes):
        raise OSError("synthetic unwritable preferences")

    monkeypatch.setattr(PreferencesService, "update", reject_settings_write)
    window, editor = _editor(qtbot)
    _startup_option(editor).setChecked(False)
    _save(editor)
    assert registration == [prior_command]
    assert service.load() == original
