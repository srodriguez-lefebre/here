"""First-run wiring through the real production desktop and fixed settings file."""

import re
from pathlib import Path

import pytest
from here.config.paths import configuration_paths, get_preferences_path
from here.config.preferences import PreferencesService
from here.ui.first_run import FirstRunDialog
from here.ui.gui import create_production_desktop
from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import QApplication, QLabel, QMessageBox, QPushButton, QStatusBar

pytestmark = pytest.mark.usefixtures("owned_desktops")


@pytest.fixture
def isolated_desktop(monkeypatch, tmp_path):
    root = tmp_path / "custom library"
    sessions = tmp_path / "custom recordings"
    ini = tmp_path / "legacy.ini"
    cwd = tmp_path / "starting cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.setenv("HERE_DATA_DIR", str(root))
    monkeypatch.setenv("HERE_SETTINGS_FILE", str(ini))
    monkeypatch.setenv("HERE_ENV_FILE", str(tmp_path / "absent.env"))
    monkeypatch.setenv("TRANSCRIPTIONS_DIR", str(sessions))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    def forbidden(*_args, **_kwargs):
        pytest.fail("First-run wiring attempted provider or network work")

    monkeypatch.setattr("socket.socket.connect", forbidden)
    monkeypatch.setattr("here.transcription.client.OpenAI", forbidden)
    return root, sessions, QSettings(str(ini), QSettings.Format.IniFormat)


def _visible_first_runs() -> list[FirstRunDialog]:
    return [
        widget
        for widget in QApplication.topLevelWidgets()
        if isinstance(widget, FirstRunDialog) and widget.isVisible()
    ]


def _first_run_dialog(qtbot) -> FirstRunDialog:
    def shown():
        assert _visible_first_runs(), "An absent fixed settings file must open FirstRunDialog"

    qtbot.waitUntil(shown)
    dialogs = _visible_first_runs()
    assert len(dialogs) == 1
    qtbot.addWidget(dialogs[0])
    return dialogs[0]


def _accept(qtbot, dialog: FirstRunDialog) -> None:
    buttons = [button for button in dialog.findChildren(QPushButton) if button.text() == "Continuar"]
    assert len(buttons) == 1
    qtbot.mouseClick(buttons[0], Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: not _visible_first_runs())


def _show_desktop():
    desktop = create_production_desktop()
    desktop.show()
    return desktop


@pytest.mark.parametrize(
    ("credential", "status"),
    [(None, "ausente"), ("synthetic-first-run-key", "disponible")],
    ids=["keyless", "key-available"],
)
def test_first_run_wires_effective_paths_and_only_acceptance_persists(
    isolated_desktop, monkeypatch, qtbot, credential, status
):
    root, sessions, _ = isolated_desktop
    if credential is not None:
        monkeypatch.setenv("OPENAI_API_KEY", credential)
    prefs = get_preferences_path()
    assert not prefs.exists()

    desktop = _show_desktop()
    dialog = _first_run_dialog(qtbot)
    text = "\n".join(label.text() for label in dialog.findChildren(QLabel))
    assert str(root) in text
    assert str(sessions) in text
    assert f"Credencial de OpenAI {status}." in text
    if credential is not None:
        assert credential not in text
    assert not prefs.exists(), "Opening the first-run dialog must leave preferences absent"

    _accept(qtbot, dialog)
    assert prefs.is_file()
    assert not (root / "settings.json").exists()
    assert PreferencesService().load().intelligence_mode == "local"
    if credential is not None:
        assert credential.encode() not in prefs.read_bytes()
    qtbot.waitUntil(lambda: not desktop.jobs.busy)


@pytest.mark.parametrize("dismissal", ["window-close", "escape"])
def test_dismissing_first_run_persists_fixed_preferences(isolated_desktop, qtbot, dismissal):
    root, _, legacy = isolated_desktop
    legacy_accent = "#31a09b"
    legacy.setValue("visual/accent", legacy_accent)
    legacy.sync()
    prefs = get_preferences_path()

    desktop = _show_desktop()
    dialog = _first_run_dialog(qtbot)
    assert not prefs.exists()
    if dismissal == "window-close":
        dialog.close()
    else:
        qtbot.keyClick(dialog, Qt.Key.Key_Escape)
    qtbot.waitUntil(lambda: not _visible_first_runs() and not desktop.jobs.busy)

    assert prefs.is_file()
    assert not (root / "settings.json").exists()
    assert PreferencesService().load().accent == legacy_accent
    desktop.main_window.hide()
    desktop.bridge.close()

    restarted = _show_desktop()
    qtbot.waitUntil(lambda: not restarted.jobs.busy)
    assert not _visible_first_runs()
    assert restarted.preferences.accent.name() == legacy_accent


def test_exiting_during_first_run_leaves_fixed_preferences_absent(
    isolated_desktop, monkeypatch, qtbot
):
    prefs = get_preferences_path()
    desktop = _show_desktop()
    _first_run_dialog(qtbot)
    assert not prefs.exists()
    monkeypatch.setattr(QApplication, "quit", lambda _application: None)

    desktop.request_exit()

    qtbot.waitUntil(lambda: not _visible_first_runs() and not desktop.jobs.busy)
    assert not prefs.exists()


def test_failed_first_run_save_keeps_preferences_absent_and_allows_retry(
    isolated_desktop, monkeypatch, qtbot
):
    prefs = get_preferences_path()
    desktop = _show_desktop()
    dialog = _first_run_dialog(qtbot)
    warnings = []

    def dismiss_warning(_parent, title, message):
        warnings.append((title, message))
        return QMessageBox.StandardButton.Ok

    monkeypatch.setattr(QMessageBox, "warning", dismiss_warning)
    blocked_lock = prefs.with_name("settings.lock")
    blocked_lock.mkdir(parents=True)
    button = next(b for b in dialog.findChildren(QPushButton) if b.text() == "Continuar")
    qtbot.mouseClick(button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: bool(warnings))

    assert not prefs.exists()
    assert _visible_first_runs() == [dialog]
    blocked_lock.rmdir()
    _accept(qtbot, dialog)
    assert prefs.is_file()
    qtbot.waitUntil(lambda: not desktop.jobs.busy)


def test_first_run_imports_legacy_accent_once_and_restart_uses_json(
    isolated_desktop, monkeypatch, tmp_path, qtbot
):
    _, _, legacy = isolated_desktop
    legacy_accent = "#31a09b"
    legacy.setValue("visual/accent", legacy_accent)
    legacy.sync()

    first = _show_desktop()
    dialog = _first_run_dialog(qtbot)
    _accept(qtbot, dialog)
    assert PreferencesService().load().accent == legacy_accent
    assert first.preferences.accent.name() == legacy_accent
    qtbot.waitUntil(lambda: not first.jobs.busy)
    first.main_window.hide()
    first.bridge.close()

    legacy.setValue("visual/accent", "#fe9940")
    legacy.sync()
    next_cwd = tmp_path / "restart cwd"
    next_cwd.mkdir()
    monkeypatch.chdir(next_cwd)
    second = _show_desktop()
    qtbot.waitUntil(lambda: not second.jobs.busy)
    assert second.preferences.accent.name() == legacy_accent
    assert not _visible_first_runs()
    assert PreferencesService().load().accent == legacy_accent


def test_first_run_acceptance_preserves_preferences_saved_while_dialog_open(
    isolated_desktop, qtbot
):
    _, _, legacy = isolated_desktop
    legacy.setValue("visual/accent", "#31a09b")
    legacy.sync()
    prefs = get_preferences_path()

    desktop = _show_desktop()
    dialog = _first_run_dialog(qtbot)
    assert not prefs.exists()
    current = PreferencesService().update(accent="#fe9940", log_level="DEBUG")
    saved = prefs.read_bytes()

    _accept(qtbot, dialog)
    assert prefs.read_bytes() == saved
    assert desktop.preferences.accent.name() == current.accent
    qtbot.waitUntil(lambda: not desktop.jobs.busy)


def _visible_diagnostic() -> str:
    fragments = []
    for widget in QApplication.allWidgets():
        if widget.isVisible():
            if isinstance(widget, QLabel):
                fragments.append(widget.text())
            elif isinstance(widget, QMessageBox):
                fragments.extend((widget.text(), widget.informativeText()))
            elif isinstance(widget, QStatusBar):
                fragments.append(widget.currentMessage())
    return "\n".join(fragments)


def test_unreadable_preferences_with_override_show_diagnostic_and_preserve_bytes(
    isolated_desktop, qtbot
):
    root, sessions, _ = isolated_desktop
    prefs = get_preferences_path()
    prefs.parent.mkdir(parents=True)
    malformed = b'{"schema_version":1,synthetic-invalid-json}'
    prefs.write_bytes(malformed)
    paths = configuration_paths()
    assert paths.preferences_error
    assert paths.data_dir == root

    desktop = _show_desktop()
    assert Path(desktop.controller.output_dir) == sessions
    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    display = _visible_diagnostic()
    assert paths.preferences_error in display or re.search(
        r"(leer|read).*(ajustes|preferencias|settings)", display, re.I
    ), "Starting with a valid override must still display the fixed-file error"
    assert malformed.decode("ascii") not in display
    assert not _visible_first_runs()
    assert prefs.read_bytes() == malformed
