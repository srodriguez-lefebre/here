"""Exercise the actual Qt cancellation buttons through Capture and the Halo menu."""

from unittest.mock import create_autospec

import numpy as np
import pytest
from here.application import ApplicationState, HereApplicationController
from here.application.contracts import LivePipeline
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QAbstractButton, QApplication, QMessageBox
from test_application_controller import FakeCapture
from test_here_desktop_integration import workspace as workspace
from test_ui_capture_design import recorder as recorder


@pytest.mark.parametrize("surface", ["capture", "halo"])
@pytest.mark.parametrize(
    "state",
    [
        ApplicationState.RECORDING,
        ApplicationState.PAUSED,
        ApplicationState.STOPPING,
        ApplicationState.PROCESSING,
    ],
)
def test_cancel_confirmation_only_dispatches_on_explicit_click(recorder, qtbot, surface, state):
    core, desktop = recorder
    processing = state in {ApplicationState.STOPPING, ApplicationState.PROCESSING}
    core.set_state(state, recoverable=processing)
    window = desktop.main_window
    qtbot.waitUntil(lambda: window.snapshot.state is state)
    if surface == "capture":
        button = window.findChild(QAbstractButton, "cancelButton")
        assert button is not None and button.isVisible() and button.isEnabled()
        request = button.click
    else:
        menu = desktop.overlay.build_context_menu()
        name = "cancelProcessingAction" if processing else "cancelRecordingAction"
        action = menu.findChild(QAction, name)
        assert action and action.isEnabled()
        request = action.trigger

    for key in (Qt.Key.Key_Return, Qt.Key.Key_Escape, "cancel", "yes"):
        handled = []

        def respond():
            dialog = QApplication.activeModalWidget()
            assert isinstance(dialog, QMessageBox)
            try:
                if isinstance(key, Qt.Key):
                    qtbot.keyClick(dialog, key)
                else:
                    option = (
                        QMessageBox.StandardButton.Yes
                        if key == "yes"
                        else QMessageBox.StandardButton.Cancel
                    )
                    response = dialog.button(option)
                    assert response is not None
                    qtbot.mouseClick(response, Qt.MouseButton.LeftButton)
                handled.append(not dialog.isVisible())
            finally:
                if dialog.isVisible():
                    dialog.reject()

        QTimer.singleShot(10, respond)
        request()
        assert handled == [True]
        if key != "yes":
            assert core.command_log == []
            assert core.snapshot.state is state

    assert core.command_log == ["cancel"]
    assert core.snapshot.state is ApplicationState.CANCELLED
    assert core.snapshot.recoverable is processing
    qtbot.waitUntil(lambda: window.snapshot.state is ApplicationState.CANCELLED)


@pytest.mark.parametrize(
    ("initial", "later"),
    [
        (ApplicationState.RECORDING, ApplicationState.PROCESSING),
        (ApplicationState.PROCESSING, ApplicationState.RECORDING),
        (ApplicationState.PROCESSING, ApplicationState.COMPLETED),
    ],
)
def test_stale_confirmation_cannot_cancel_a_different_operation(recorder, qtbot, initial, later):
    core, desktop = recorder
    core.set_state(initial)
    window = desktop.main_window
    qtbot.waitUntil(lambda: window.snapshot.state is initial)
    button = window.findChild(QAbstractButton, "cancelButton")
    assert button is not None

    def transition():
        dialog = QApplication.activeModalWidget()
        assert isinstance(dialog, QMessageBox)
        core.set_state(later)
        dialog.button(QMessageBox.StandardButton.Yes).click()

    QTimer.singleShot(10, transition)
    button.click()
    assert not core.command_log and core.snapshot.state is later


def test_realtime_yes_reaches_capture_and_stops_live_worker(workspace, qtbot):
    memory, _, show = workspace
    capture = FakeCapture()
    live = create_autospec(LivePipeline, instance=True, spec_set=True)
    sinks = []

    def open_capture(request, sink):
        assert request.mode == "realtime"
        sinks.append(sink)
        return capture

    controller = HereApplicationController(
        memory_service=memory,
        capture_factory=open_capture,
        live_factory=lambda *_: live,
    )
    desktop, start = show(controller, "realtime")
    window = desktop.main_window
    cancel = window.findChild(QAbstractButton, "cancelButton")
    assert cancel is not None

    def confirm():
        dialog = QApplication.activeModalWidget()
        assert isinstance(dialog, QMessageBox)
        dialog.button(QMessageBox.StandardButton.Yes).click()

    start.click()
    try:
        qtbot.waitUntil(lambda: window.snapshot.state is ApplicationState.RECORDING)
        sinks[0]("microphone", np.zeros((1600, 1), dtype=np.int16), 16000, 1)
        live.submit_block.assert_called_once()
        QTimer.singleShot(10, confirm)
        qtbot.mouseClick(cancel, Qt.MouseButton.LeftButton)
        assert capture.cancelled
    finally:
        if not capture.cancelled:
            capture.cancel()
        result = controller.wait_until_terminal(5)
    live.request_abort.assert_called()
    live.abort.assert_called()
    live.cleanup.assert_called()
    live.complete.assert_not_called()
    assert result.state is ApplicationState.CANCELLED
    assert not result.recoverable and result.session_dir is None
    qtbot.waitUntil(lambda: start.isEnabled() and not desktop.overlay.isVisible())
