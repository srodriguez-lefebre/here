"""Tray lifecycle and login launch using Qt widgets and a fake tray platform."""

import sys
from threading import Event

import pytest
from here.application import ApplicationState
from here.config.paths import ConfigurationPaths
from here.config.preferences import Preferences, PreferencesService
from here.ui import gui
from here.ui.app import HereDesktop
from here.ui.contract import ApplicationUiAdapter
from here.ui.fake_controller import FakeApplicationController
from here.ui.first_run import FirstRunDialog
from here.ui.preferences_editor import PreferencesEditor
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QCheckBox, QLabel, QPushButton, QSystemTrayIcon

pytestmark = pytest.mark.usefixtures("owned_desktops")


@pytest.fixture
def tray_platform(monkeypatch):
    visible = set()

    def set_visible(icon, on):
        if on:
            visible.add(icon)
        else:
            visible.discard(icon)

    monkeypatch.setattr(QSystemTrayIcon, "isSystemTrayAvailable", staticmethod(lambda: True))
    monkeypatch.setattr(QSystemTrayIcon, "show", lambda icon: set_visible(icon, True))
    monkeypatch.setattr(QSystemTrayIcon, "hide", lambda icon: set_visible(icon, False))
    monkeypatch.setattr(QSystemTrayIcon, "setVisible", set_visible)
    monkeypatch.setattr(QSystemTrayIcon, "isVisible", lambda icon: icon in visible)
    return visible


@pytest.fixture
def desktop_factory(qapp, qtbot, tmp_path, monkeypatch, tray_platform):
    quit_calls = []
    monkeypatch.setattr(QApplication, "quit", staticmethod(lambda: quit_calls.append(True)))

    def create(*, residence=False, first_run=False, guard_root=False):
        root = tmp_path / "library"
        core = FakeApplicationController()
        settings = QSettings(str(tmp_path / "legacy.ini"), QSettings.Format.IniFormat)
        if guard_root:
            monkeypatch.setenv("HERE_DATA_DIR", str(root))
        adapter = ApplicationUiAdapter(core, root, active_root=root if guard_root else None)
        desktop = HereDesktop(qapp, adapter, settings=settings)
        qtbot.waitUntil(lambda: not desktop.jobs.busy)
        preferences = (
            Preferences(close_to_tray=residence)
            if first_run
            else PreferencesService().update(close_to_tray=residence)
        )
        desktop.configure_startup(
            ConfigurationPaths(root, preferences, tmp_path / "absent.env"),
            root,
            credential_available=False,
        )
        return core, desktop, quit_calls

    return create


def _trigger(tray_platform, label):
    assert len(tray_platform) == 1, "Tray residence must expose one icon"
    menu = next(iter(tray_platform)).contextMenu()
    assert menu is not None
    actions = {action.text().replace("&", ""): action for action in menu.actions()}
    assert label in actions
    assert actions[label].isEnabled()
    actions[label].trigger()


def test_default_close_hides_active_work_and_exits_after_hidden_terminal(
    desktop_factory, qtbot, tray_platform
):
    core, desktop, quit_calls = desktop_factory()
    desktop.show()
    core.set_state(ApplicationState.PROCESSING)
    qtbot.waitUntil(desktop.overlay.isVisible)

    desktop.main_window.close()

    assert not desktop.main_window.isVisible()
    assert desktop.overlay.isVisible()
    assert not quit_calls
    assert not tray_platform
    core.complete()
    desktop.overlay.terminalDisplayFinished.emit()
    qtbot.waitUntil(lambda: quit_calls == [True])
    assert core.command_log == []


def test_tray_idle_close_open_and_new_recording(desktop_factory, qtbot, tray_platform):
    core, desktop, quit_calls = desktop_factory(residence=True)
    desktop.show()
    desktop.main_window.close()

    assert not desktop.main_window.isVisible()
    assert not quit_calls, "Closing an idle window with tray residence must keep Here open"
    assert core.command_log == []
    _trigger(tray_platform, "Abrir")
    assert desktop.main_window.isVisible()
    assert core.command_log == []
    desktop.main_window.close()

    _trigger(tray_platform, "Iniciar")

    qtbot.waitUntil(desktop.overlay.isVisible)
    assert core.command_log == ["start"]
    assert not quit_calls


def test_tray_remains_available_after_hidden_processing_finishes(
    desktop_factory, qtbot, tray_platform
):
    core, desktop, quit_calls = desktop_factory(residence=True)
    desktop.show()
    core.set_state(ApplicationState.PROCESSING)
    qtbot.waitUntil(desktop.overlay.isVisible)
    desktop.main_window.close()
    assert not desktop.main_window.isVisible()
    assert desktop.overlay.isVisible()

    core.complete()
    desktop.overlay.terminalDisplayFinished.emit()

    assert not quit_calls, "Terminal overlay completion must keep the opted-in tray alive"
    _trigger(tray_platform, "Abrir")
    assert desktop.main_window.isVisible()
    assert core.command_log == []


def test_hidden_tray_new_surfaces_root_admission_error(
    desktop_factory, tray_platform, tmp_path, monkeypatch
):
    core, desktop, quit_calls = desktop_factory(residence=True, guard_root=True)
    window = desktop.main_window
    desktop.show()
    window.close()
    assert not window.isVisible()
    monkeypatch.setenv("HERE_DATA_DIR", str(tmp_path / "moved-library"))

    _trigger(tray_platform, "Iniciar")

    assert core.command_log == []
    assert not quit_calls
    assert window.isVisible(), "Tray refusal must bring the error into view"
    assert any(
        label.isVisible() and "La ubicación de la biblioteca cambió." in label.text()
        for label in window.findChildren(QLabel)
    ), "The visible window must preserve the existing root-admission diagnostic"


@pytest.mark.parametrize("initial", [ApplicationState.RECORDING, ApplicationState.PROCESSING])
def test_tray_exit_waits_for_capture_and_background_worker(
    desktop_factory, qtbot, tray_platform, initial
):
    core, desktop, quit_calls = desktop_factory(residence=True)
    desktop.show()
    core.set_state(initial)
    qtbot.waitUntil(desktop.overlay.isVisible)
    desktop.main_window.close()
    assert not desktop.main_window.isVisible()
    assert desktop.overlay.isVisible()

    release = Event()
    desktop.jobs.submit("synthetic", release.wait)
    try:
        _trigger(tray_platform, "Salir")
        assert core.command_log == (["stop"] if initial is ApplicationState.RECORDING else [])
        assert core.snapshot.state is ApplicationState.PROCESSING
        assert not quit_calls

        core.set_state(ApplicationState.COMPLETED, worker_complete=False)
        desktop.overlay.terminalDisplayFinished.emit()
        assert not quit_calls
        release.set()
        qtbot.waitUntil(lambda: not desktop.jobs.busy)
        assert not quit_calls, "Exit must wait for the capture worker after the Qt job drains"

        core.complete()
        qtbot.waitUntil(lambda: quit_calls == [True])
        assert core.command_log == (["stop"] if initial is ApplicationState.RECORDING else [])
    finally:
        release.set()


def test_saving_tray_preference_updates_the_running_desktop(desktop_factory, qtbot, tray_platform):
    core, desktop, quit_calls = desktop_factory()
    desktop.show()
    action = next(
        action for action in desktop.main_window.menuBar().actions() if action.text() == "Ajustes"
    )

    def set_residence(enabled):
        action.trigger()
        dialog = QApplication.activeModalWidget()
        assert dialog is not None
        editor = dialog.findChild(PreferencesEditor)
        assert editor is not None
        (checkbox,) = [
            item for item in editor.findChildren(QCheckBox) if "bandeja" in item.text().lower()
        ]
        assert checkbox.isChecked() != enabled
        checkbox.setChecked(enabled)
        (save,) = [b for b in dialog.findChildren(QPushButton) if b.text() == "Guardar y cerrar"]
        save.click()
        qtbot.waitUntil(lambda: QApplication.activeModalWidget() is None)

    assert not tray_platform
    set_residence(True)
    assert PreferencesService().load().close_to_tray
    qtbot.waitUntil(lambda: len(tray_platform) == 1)

    set_residence(False)
    assert not PreferencesService().load().close_to_tray
    qtbot.waitUntil(lambda: not tray_platform)
    assert core.command_log == []
    assert not quit_calls


@pytest.mark.parametrize(
    ("residence", "available", "first_run", "shown"),
    [
        (True, True, False, False),
        (True, False, False, True),
        (False, True, False, True),
        (True, True, True, True),
    ],
    ids=["resident", "unavailable", "opt-out", "first-run"],
)
def test_minimized_login_respects_startup_visibility(
    desktop_factory, monkeypatch, tray_platform, residence, available, first_run, shown
):
    exit_code = 23

    class LoginEventLoop:
        def exec(self) -> int:
            return exit_code

    monkeypatch.setattr(QSystemTrayIcon, "isSystemTrayAvailable", staticmethod(lambda: available))
    core, desktop, quit_calls = desktop_factory(residence=residence, first_run=first_run)
    monkeypatch.setattr(sys, "argv", ["here.exe", "--minimized"])
    monkeypatch.setattr(gui, "create_production_desktop", lambda: desktop)
    monkeypatch.setattr(gui, "application_instance", lambda _arguments: LoginEventLoop())

    def forbid_network(*_args, **_kwargs):
        pytest.fail("Login launch attempted provider or network work")

    monkeypatch.setattr("socket.socket.connect", forbid_network)
    monkeypatch.setattr("here.transcription.client.OpenAI", forbid_network)

    assert gui.main() == exit_code
    assert desktop.main_window.isVisible() is shown
    if first_run:
        dialog = desktop.main_window.findChild(FirstRunDialog)
        assert dialog is not None and dialog.isVisible()
    if not shown:
        assert len(tray_platform) == 1
    assert core.command_log == []
    assert not quit_calls
