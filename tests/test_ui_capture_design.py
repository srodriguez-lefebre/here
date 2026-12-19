"""Capture choices, recovery and live state as exposed to desktop users."""

import pytest
from here.application import ApplicationSnapshot, ApplicationState, SourceMode
from here.application.models import OpenedSource
from here.application.recovery import RecoveryCandidate
from here.ui.app import HereDesktop
from here.ui.contract import ApplicationUiAdapter
from here.ui.fake_controller import FakeApplicationController
from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QAccessible
from PySide6.QtWidgets import QAbstractButton, QComboBox, QLabel


@pytest.fixture
def recorder(owned_desktops, qapp, qtbot, tmp_path):
    core = FakeApplicationController()
    settings = QSettings(str(tmp_path / "preview.ini"), QSettings.Format.IniFormat)
    desktop = HereDesktop(qapp, ApplicationUiAdapter(core, tmp_path), settings=settings)
    desktop.show()
    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    return core, desktop


@pytest.mark.parametrize(
    ("mode", "word", "via_button"),
    [
        (SourceMode.MICROPHONE, "micrófono", True),
        (SourceMode.SYSTEM_AUDIO, "sistema", False),
    ],
)
def test_source_choice_is_explicit_exclusive_and_used_for_start(
    recorder, qtbot, mode, word, via_button
):
    core, desktop = recorder
    window = desktop.main_window
    choices = {
        SourceMode.BOTH: window.findChild(QAbstractButton, "sourceBoth"),
        SourceMode.MICROPHONE: window.findChild(QAbstractButton, "sourceMicrophone"),
        SourceMode.SYSTEM_AUDIO: window.findChild(QAbstractButton, "sourceSystem"),
    }
    for button in choices.values():
        assert button is not None and button.isVisible()
        assert button.focusPolicy() != Qt.FocusPolicy.NoFocus
        assert QAccessible.queryAccessibleInterface(button).text(QAccessible.Text.Name)
    assert choices[SourceMode.BOTH].isChecked()
    source = window.findChild(QLabel, "sourceLabel")
    initial = source.text()
    choices[mode].setFocus()
    qtbot.keyClick(choices[mode], Qt.Key.Key_Space)
    assert [key for key, button in choices.items() if button.isChecked()] == [mode]
    assert source.text() != initial and word in source.text().casefold()
    assert core.command_log == []

    window.set_background_busy(True)
    assert all(not button.isEnabled() for button in choices.values())
    window.set_background_busy(False)
    if via_button:
        window.findChild(QAbstractButton, "startButton").click()
    else:
        window.start_new_recording()
    assert core.command_log == ["start"]
    assert core.last_request.source_mode is mode
    qtbot.waitUntil(lambda: window.snapshot.state is ApplicationState.RECORDING)
    assert all(not button.isEnabled() for button in choices.values())
    device = OpenedSource(mode.value, "Synthetic USB", 2, 48000, 2)
    window.set_snapshot(
        ApplicationSnapshot(state=ApplicationState.RECORDING, opened_sources=(device,))
    )
    assert device.device_name in source.text()


def test_recovery_controls_follow_available_sessions_and_errors(recorder, tmp_path):
    _, desktop = recorder
    window = desktop.main_window
    selector = window.findChild(QComboBox, "recoverySelector")
    retry = window.findChild(QAbstractButton, "recoverButton")
    window.set_recovery([])
    assert not selector.isVisible() and not retry.isVisible()
    candidate = RecoveryCandidate(tmp_path, "Demo", 4, "failed", None, True)
    window.set_recovery([candidate])
    assert selector.isVisible() and selector.currentData() == candidate
    assert retry.isVisible() and retry.isEnabled()
    window.set_recovery([], RuntimeError("Synthetic recovery error"))
    label = window.findChild(QLabel, "recoveryLabel")
    assert label.isVisible() and "Synthetic recovery error" in label.text()


def test_live_indicator_announces_each_active_phase(recorder):
    _, desktop = recorder
    names = []
    for state in ApplicationState:
        snapshot = ApplicationSnapshot(state=state)
        if snapshot.has_active_work:
            desktop.overlay.set_snapshot(snapshot)
            names.append(desktop.overlay.accessibleName().strip())
    assert all(names) and len(set(names)) == len(names)


def test_main_window_supplies_the_tray_brand_icon(recorder):
    _, desktop = recorder
    assert not desktop.main_window.windowIcon().isNull()
