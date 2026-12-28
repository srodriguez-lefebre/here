"""Capture choices, recovery and live state as exposed to desktop users."""

import pytest
from here.application import ApplicationSnapshot, ApplicationState, SourceMode
from here.application.diagnostics import AudioDiagnosticsService
from here.application.models import OpenedSource
from here.application.recovery import RecoveryCandidate, RecoveryService
from here.ui import preview
from here.ui.app import HereDesktop
from here.ui.capture import CaptureMonitor
from here.ui.contract import ApplicationUiAdapter
from here.ui.fake_controller import FakeApplicationController
from here.ui.first_run import FirstRunDialog
from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QAccessible
from PySide6.QtWidgets import QAbstractButton, QComboBox, QLabel


def test_capture_meter_and_wave_show_quiet_voice_above_the_dead_zone(qtbot):
    monitor = CaptureMonitor()
    qtbot.addWidget(monitor)
    monitor.set_state(ApplicationState.RECORDING)
    values = []
    for peak in (0.0, 0.0019, 0.002, 0.015, 0.02, 0.03, 0.1, 0.5, 1.0):
        monitor.set_level(peak)
        values.append(monitor.level.value())
    assert values[:2] == [0, 0] and values[-1] == 100
    assert 10 <= values[4] <= 25
    assert all(a < b for a, b in zip(values[1:], values[2:]))
    assert [round(sample * 100) for sample in monitor._history] == values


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


def test_recovery_controls_live_only_in_library_and_preserve_the_selected_retry(
    recorder, qtbot, tmp_path
):
    core, desktop = recorder
    window = desktop.main_window
    library = window.library
    selector = library.findChild(QComboBox, "recoverySelector")
    retry = library.findChild(QAbstractButton, "recoverButton")
    label = library.findChild(QLabel, "recoveryLabel")
    assert selector is not None and retry is not None and label is not None
    unavailable = RecoveryCandidate(
        tmp_path / "empty", "Empty", float("nan"), "failed", None, False
    )
    candidate = RecoveryCandidate(tmp_path, "20261219_103242", 1045, "failed", None, True)
    window.set_recovery([unavailable, candidate])
    assert not any(widget.isVisible() for widget in (selector, retry, label))
    window.tabs.setCurrentWidget(library)
    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    selector.setCurrentIndex(0)
    assert "Duración desconocida" in selector.currentText()
    assert not retry.isEnabled()
    selector.setCurrentIndex(1)
    assert selector.isVisible() and selector.currentData() == candidate
    assert "19/12/2026 10:32:42" in selector.currentText()
    assert "17:25" in selector.currentText()
    assert retry.isVisible() and retry.isEnabled()
    window.set_recovery_error(RuntimeError("Synthetic retry failure"))
    assert label.isVisible() and "Synthetic retry failure" in label.text()
    assert selector.currentData() == candidate and retry.isEnabled()
    window.set_background_busy(True)
    assert not selector.isEnabled() and not retry.isEnabled()
    window.set_background_busy(False)
    window.set_recovery([], RuntimeError("Synthetic recovery error"))
    assert label.isVisible() and "Synthetic recovery error" in label.text()
    assert not selector.isVisible() and not retry.isVisible()
    window.set_recovery([])
    assert not any(widget.isVisible() for widget in (selector, retry, label))

    window.tabs.setCurrentIndex(0)
    window.set_snapshot(ApplicationSnapshot(state=ApplicationState.FAILED, recoverable=True))
    last_retry = window.findChild(QAbstractButton, "retryButton")
    assert last_retry is not None and last_retry.isVisible()
    assert core.command_log == []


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


@pytest.mark.parametrize("scenario", ["diagnostics", "recording"])
def test_preview_keeps_capture_synthetic_and_finishes(
    scenario, owned_desktops, qapp, qtbot, tmp_path, monkeypatch
):
    desktops = []
    attempts = []

    def desktop_for_preview(application, controller):
        settings = QSettings(str(tmp_path / "preview.ini"), QSettings.Format.IniFormat)
        desktop = HereDesktop(application, controller, settings=settings)
        desktops.append(desktop)
        return desktop

    def drive():
        (desktop,) = desktops
        window = desktop.main_window
        qtbot.waitUntil(lambda: not desktop.jobs.busy)

        def click(name: str) -> None:
            button = window.findChild(QAbstractButton, name)
            assert button is not None and button.isEnabled()
            button.click()

        if scenario == "diagnostics":
            for name in ("devicesButton", "testMicrophoneButton", "testSystemButton"):
                click(name)
                qtbot.waitUntil(lambda: not desktop.jobs.busy)
        else:
            click("startButton")
            qtbot.waitUntil(lambda: window.snapshot.state is ApplicationState.RECORDING)
            click("stopButton")
            qtbot.waitUntil(
                lambda: window.snapshot.state is ApplicationState.COMPLETED, timeout=4000
            )
            qtbot.waitUntil(lambda: not desktop.jobs.busy)
        return 0

    def forbidden(method):
        def spy(*args, **kwargs):
            attempts.append(method)
            raise AssertionError(f"Preview reached production {method}")

        return spy

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(RecoveryService, "discover", forbidden("discover"))
    for method in ("devices", "test_signal"):
        monkeypatch.setattr(AudioDiagnosticsService, method, forbidden(method))
    monkeypatch.setattr(preview, "HereDesktop", desktop_for_preview)
    monkeypatch.setattr(type(qapp), "exec", lambda _app: drive())
    assert preview.main() == 0
    assert not attempts


def test_compact_recording_restores_by_keyboard_and_pause_freezes_elapsed(recorder, qtbot):
    core, desktop = recorder
    window = desktop.main_window
    window.findChild(QAbstractButton, "startButton").click()
    qtbot.waitUntil(desktop.overlay.isVisible)
    compact = window.findChild(QAbstractButton, "compactButton")
    assert compact is not None and compact.isVisible()
    qtbot.mouseClick(compact, Qt.MouseButton.LeftButton)
    assert not window.isVisible() and desktop.overlay.isVisible()
    assert core.snapshot.state is ApplicationState.RECORDING
    qtbot.waitUntil(desktop.overlay.hasFocus)
    qtbot.keyClick(desktop.overlay, Qt.Key.Key_Return)
    qtbot.waitUntil(window.isVisible)
    assert core.command_log == ["start"]

    window.findChild(QAbstractButton, "pauseButton").click()
    qtbot.waitUntil(lambda: window.snapshot.state is ApplicationState.PAUSED)
    elapsed = window.findChild(QLabel, "elapsed")
    paused = elapsed.text()
    qtbot.wait(1100)
    assert paused and elapsed.text() == paused


@pytest.mark.parametrize("prior_recording", [False, True])
def test_retry_shows_saved_audio_without_a_live_clock_or_previous_devices(
    recorder, prior_recording
):
    _, desktop = recorder
    window = desktop.main_window
    window.findChild(QAbstractButton, "sourceMicrophone").click()
    source = window.findChild(QLabel, "sourceLabel")
    elapsed = window.findChild(QLabel, "elapsed")
    device = OpenedSource("microphone", "Previous USB", 2, 48000, 2)
    if prior_recording:
        for state in (ApplicationState.RECORDING, ApplicationState.FAILED):
            window.set_snapshot(ApplicationSnapshot(state=state, opened_sources=(device,)))

    retry = ApplicationSnapshot(
        state=ApplicationState.PROCESSING, opened_sources=(device,) if prior_recording else ()
    )
    for _ in range(2):
        window.set_snapshot(retry)
        assert source.isVisible() and "Audio guardado" in source.text()
        assert device.device_name not in source.text()
        assert not elapsed.isVisible()

    window.set_snapshot(ApplicationSnapshot(state=ApplicationState.COMPLETED))
    window.set_snapshot(ApplicationSnapshot(state=ApplicationState.RECORDING))
    assert elapsed.isVisible()
    assert "micrófono" in source.text().casefold()


def test_first_run_explains_optional_transcript_cleanup(qtbot, tmp_path):
    dialog = FirstRunDialog(tmp_path, tmp_path / "sessions", credential_available=True)
    qtbot.addWidget(dialog)
    dialog.show()
    sentences = (
        sentence.casefold()
        for label in dialog.findChildren(QLabel)
        if label.isVisible()
        for sentence in label.text().split(".")
    )
    terms = ("si ", "limpieza", "envía", "transcripción", "openai")
    assert any(all(term in sentence for term in terms) for sentence in sentences)
