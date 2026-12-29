from dataclasses import asdict, replace
from threading import current_thread, main_thread

import pytest
from here.application import ApplicationState
from here.application.diagnostics import AudioDiagnosticsService
from here.memory.projects import ProjectStore
from here.recording.diagnostics import AudioDeviceInfo, SignalTestResult
from here.ui.app import HereDesktop
from here.ui.contract import ApplicationUiAdapter
from here.ui.fake_controller import FakeApplicationController
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QApplication, QPushButton

MIC = AudioDeviceInfo("microphone", "USB", 7, 48000, 1)
OUTPUT = AudioDeviceInfo("system audio", "HDMI", 2, 48000, 2)


@pytest.fixture
def desktop(owned_desktops, qtbot, qapp, tmp_path):
    class Diagnostics:
        def available_devices(self, *, during_capture):
            assert current_thread() is not main_thread()
            return MIC, OUTPUT

    core = FakeApplicationController()
    adapter = ApplicationUiAdapter(core, tmp_path, diagnostics_service=Diagnostics())
    ui = HereDesktop(qapp, adapter)
    qtbot.waitUntil(lambda: not ui.jobs.busy)
    return core, ui


def test_choices_survive_reindex_and_missing_device(desktop, tmp_path, qtbot):
    core, ui = desktop
    window = ui.main_window
    projects = ProjectStore(tmp_path)
    window._projects = projects
    mic = window.findChild(object, "micDeviceSelector")
    system = window.findChild(object, "systemDeviceSelector")
    assert mic.count() == system.count() == 2
    assert mic.itemData(0) is system.itemData(0) is None
    mic.setCurrentIndex(1)
    system.setCurrentIndex(1)
    window.findChild(object, "sourceMicrophone").click()
    assert system.isHidden() and not mic.isHidden()
    window.findChild(object, "sourceSystem").click()
    assert mic.isHidden() and not system.isHidden()
    window.findChild(object, "sourceBoth").click()
    saved = projects.project("general")["capture"]
    assert saved["microphone_device_name"] == "USB"
    assert saved["system_device_name"] == "HDMI"
    assert "microphone_device_id" not in saved
    window._load_project(projects.create("Other"))
    assert mic.currentIndex() == system.currentIndex() == 0
    window._load_project("general")
    window.set_available_devices((replace(MIC, index=8),))
    assert window.capture_options()["system_device_id"] is None
    window.set_available_devices((replace(MIC, index=8), OUTPUT))
    window.start_new_recording()
    qtbot.waitUntil(lambda: core.last_request is not None)
    assert core.last_request.microphone_device_id == 8
    assert core.last_request.system_device_id == 2


def action(menu, title):
    return next(item for item in menu.actions() if title in item.text())


@pytest.mark.parametrize(
    "selector",
    [
        "liveMicSelector",
        "liveSystemSelector",
        "micDeviceSelector",
        "systemDeviceSelector",
        "project",
    ],
)
def test_wheel_over_closed_selector_ignores_scroll(desktop, selector):
    core, ui = desktop
    window = ui.main_window
    window.findChild(object, "sourceBoth").click()
    if selector.startswith("live"):
        core.set_state(ApplicationState.RECORDING)
    if selector == "project":
        box = window.project_bar.selector
        box.addItems(["First", "Second"])
    else:
        box = window.findChild(object, selector)
    assert box.isEnabled() and box.count() >= 2 and box.currentIndex() == 0
    requests = []
    window.deviceSwitchRequested.connect(lambda *args: requests.append(args))
    center = box.rect().center()
    wheel = QWheelEvent(
        center,
        box.mapToGlobal(center),
        QPoint(),
        QPoint(0, -120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(box, wheel)
    assert not requests
    assert box.currentIndex() == 0
    assert not wheel.isAccepted()


def test_programmatic_live_selection_does_not_request_hardware(desktop):
    core, ui = desktop
    core.set_state(ApplicationState.RECORDING)
    window = ui.main_window
    requests = []
    window.deviceSwitchRequested.connect(lambda *args: requests.append(args))
    for box in window._live_selectors.values():
        box.setCurrentIndex(1)
    assert not requests


@pytest.mark.parametrize("reset", ["signal", "switch", "new_capture"])
def test_silence_dismissal_scope_and_new_episode(desktop, reset):
    from here.ui.silence_alert import SilenceMonitor

    core, ui = desktop
    now = 0
    ui.silence_monitor = SilenceMonitor(monotonic=lambda: now)
    window = ui.main_window
    window.findChild(object, "sourceBoth").click()
    core.set_state(ApplicationState.RECORDING)
    floating, banner = ui.silence_overlay, window._silence_banner
    both = {MIC.source, OUTPUT.source}

    def dismiss(view, label):
        button = next(
            b
            for b in view.findChildren(QPushButton)
            if b.isVisibleTo(view) and label in b.accessibleName().casefold()
        )
        button.click()

    now = 121
    ui._update_silence()
    assert set(floating.visible_sources) == set(banner.visible_sources) == both
    dismiss(floating, "micrófono")
    assert floating.visible_sources == (OUTPUT.source,)
    assert set(banner.visible_sources) == both
    now = 181
    ui._update_silence()
    assert floating.visible_sources == (OUTPUT.source,)
    assert set(banner.visible_sources) == both
    dismiss(banner, "sistema")
    assert not floating.isVisible() and not floating.visible_sources
    assert banner.visible_sources == (MIC.source,)
    if reset == "new_capture":
        core.stop()
        core.set_state(ApplicationState.RECORDING)
    else:
        for source in (MIC.source, OUTPUT.source):
            if reset == "signal":
                core.set_source_levels({source: (0.2, 0.1)})
            else:
                ui.silence_monitor.channel_switched(source)
            ui._update_silence()
            assert not banner.visible_sources and not floating.visible_sources
    now += 121
    ui._update_silence()
    assert set(floating.visible_sources) == set(banner.visible_sources) == both


def test_duplicate_devices_refresh_and_restore(desktop, tmp_path):
    _, ui = desktop
    window = ui.main_window
    projects = ProjectStore(tmp_path)
    window._projects = projects
    name = "A&B <USB>"
    devices = (replace(MIC, name=name), replace(MIC, name=name, index=9))
    window.set_available_devices(devices)
    box = window.findChild(object, "micDeviceSelector")
    box.setCurrentIndex(2)
    window.set_available_devices(devices)
    assert box.currentData() == 9
    assert projects.project("general")["capture"]["microphone_device_name"] == name
    window._load_project("general")
    assert box.currentData() is None
    assert box.itemText(1) == f"{name} (#7)"
    assert window.findChild(object, "liveMicSelector").itemText(2) == f"{name} (#9)"


def test_duplicate_device_menu(qtbot):
    from here.ui.silence_alert import populate_device_menu
    from PySide6.QtWidgets import QMenu

    menu = QMenu()
    qtbot.addWidget(menu)
    devices = tuple(replace(MIC, name="A&B <USB>", index=i) for i in (7, 9))
    populate_device_menu(menu, MIC.source, devices, (), lambda *_: None)
    assert [item.text() for item in menu.actions()[1:]] == ["A&&B <USB> (#7)", "A&&B <USB> (#9)"]


def test_live_device_reindexed_while_old_index_reused(desktop, qtbot):
    from here.recording.control import OpenedSource
    from here.ui.silence_alert import populate_device_menu
    from PySide6.QtWidgets import QMenu

    _, ui = desktop
    window = ui.main_window
    opened = (OpenedSource("microphone", "USB", 7, 48000, 1),)
    window.set_snapshot(
        replace(window.snapshot, state=ApplicationState.RECORDING, opened_sources=opened)
    )
    devices = (replace(MIC, name="Other"), replace(MIC, index=9))
    window.set_available_devices(devices)
    menu = QMenu()
    qtbot.addWidget(menu)
    populate_device_menu(menu, MIC.source, devices, opened, lambda *_: None)
    assert window.findChild(object, "liveMicSelector").currentData() == 9
    assert [item.data() for item in menu.actions() if item.isChecked()] == [9]


@pytest.mark.parametrize("route", ["selector", "halo", "alert"])
def test_switch_live(desktop, qtbot, route, monkeypatch):
    from here.recording.control import OpenedSource
    from here.ui.silence_alert import SilenceMonitor

    core, ui = desktop
    monkeypatch.setattr(
        "here.ui.fake_controller._opened",
        lambda source, index: OpenedSource(source, MIC.name, index, 48000, 1),
    )
    now = 0
    ui.silence_monitor = SilenceMonitor(monotonic=lambda: now)
    ui.main_window.findChild(object, "sourceMicrophone").click()
    core.set_state(ApplicationState.RECORDING)
    qtbot.waitUntil(lambda: ui.main_window.snapshot.state is ApplicationState.RECORDING)
    now = 61
    ui._update_silence()
    assert not ui.silence_overlay.isVisible()
    assert ui.main_window._silence_banner.visible_sources == ("microphone",)
    now = 121
    ui._update_silence()
    assert "microphone" in ui.silence_overlay.visible_sources
    box = ui.main_window.findChild(object, "liveMicSelector")
    if route == "selector":
        qtbot.keyClick(box, Qt.Key.Key_Down)
    elif route == "halo":
        menu = ui.overlay.build_context_menu()
        devices = action(menu, "Cambiar dispositivo").menu()
        action(action(devices, "Micrófono").menu(), "USB").trigger()
    else:
        buttons = ui.silence_overlay.findChildren(QPushButton)
        next(b for b in buttons if b.text() == "Cambiar dispositivo").click()
        menu = QApplication.activePopupWidget()
        assert menu is not None
        action(menu, "USB").trigger()
        menu.close()
    qtbot.waitUntil(lambda: bool(core.snapshot.opened_sources) and not ui.jobs.busy)
    assert core.last_switch == ("microphone", 7)
    assert core.snapshot.opened_sources[0].device_index == box.currentData() == 7
    assert "microphone" not in ui.silence_overlay.visible_sources


def test_failed_switch_preserves_capture(desktop, qtbot, monkeypatch):
    core, ui = desktop

    def fail(source, device_id):
        assert current_thread() is not main_thread()
        raise RuntimeError("USB desconectado")

    monkeypatch.setattr(core, "switch_device", fail)
    core.set_state(ApplicationState.PAUSED)
    window = ui.main_window
    qtbot.waitUntil(lambda: window.snapshot.state is ApplicationState.PAUSED)
    box = window.findChild(object, "liveMicSelector")
    qtbot.keyClick(box, Qt.Key.Key_Down)
    qtbot.waitUntil(lambda: not ui.jobs.busy)
    assert core.snapshot.state is ApplicationState.PAUSED
    assert box.currentData() is None
    assert "USB desconectado" in window.statusBar().currentMessage()


def test_refresh_idle_and_paused_without_switching(desktop, qtbot, monkeypatch):
    core, ui = desktop
    calls = []

    def available(*, during_capture):
        assert current_thread() is not main_thread()
        calls.append(during_capture)
        return (replace(MIC, index=9 if during_capture else 8),)

    monkeypatch.setattr(ui.controller._diagnostics, "available_devices", available)
    window = ui.main_window
    window.findChild(object, "refreshDevicesButton").click()
    qtbot.waitUntil(lambda: not ui.jobs.busy)
    assert window.findChild(object, "micDeviceSelector").itemData(1) == 8
    core.set_state(ApplicationState.PAUSED)
    qtbot.waitUntil(lambda: window.snapshot.state is ApplicationState.PAUSED)
    assert not window.findChild(object, "refreshDevicesButton").isEnabled()
    window.findChild(object, "liveRefreshDevicesButton").click()
    qtbot.waitUntil(lambda: not ui.jobs.busy)
    assert window.findChild(object, "liveMicSelector").itemData(1) == 9
    assert calls == [False, True]
    assert "switch_device" not in core.command_log


def test_switch_return_updates_views_before_event(desktop, qtbot, monkeypatch):
    from here.recording.control import OpenedSource

    core, ui = desktop
    core.set_state(ApplicationState.RECORDING)
    opened = (OpenedSource("microphone", "USB", 7, 48000, 1),)
    monkeypatch.setattr(core, "switch_device", lambda source, device_id: opened)
    ui.overlay.deviceSwitchRequested.emit("microphone", 7)
    qtbot.waitUntil(lambda: not ui.jobs.busy)
    assert ui.main_window.snapshot.opened_sources == opened
    assert ui.main_window.findChild(object, "liveMicSelector").currentData() == 7


def test_legacy_combined_is_not_evidence_of_channel_silence(desktop):
    from here.ui.silence_alert import SilenceMonitor

    core, ui = desktop
    now = 0
    ui.silence_monitor = SilenceMonitor(monotonic=lambda: now)
    core.set_state(ApplicationState.RECORDING)
    assert ui._silence_timer.isActive()
    core.set_audio_level(0.4)
    now = 61
    ui._update_silence()
    assert not ui.silence_overlay.isVisible()
    core.set_source_levels({"microphone": (0.2, 0.1), "system audio": (0, 0)})
    ui._update_silence()
    assert not ui.silence_overlay.isVisible()
    assert ui.main_window._silence_banner.visible_sources == ("system audio",)
    now = 122
    ui._update_silence()
    assert ui.main_window._silence_banner.visible_sources == ("system audio", "microphone")
    assert ui.silence_overlay.visible_sources == ("system audio",)
    core.pause()
    assert not ui.silence_overlay.isVisible()
    assert not ui._silence_timer.isActive()
    core.resume()
    assert ui.silence_overlay.isVisible()
    core.stop()
    assert not ui.silence_overlay.isVisible()
    assert not ui.silence_monitor.channels
    assert not ui._silence_timer.isActive()


@pytest.mark.parametrize(
    "selector,button,device",
    [
        ("micDeviceSelector", "testMicrophoneButton", MIC),
        ("systemDeviceSelector", "testSystemButton", OUTPUT),
    ],
)
def test_signal_buttons_forward_selected_device_and_default(
    desktop, qtbot, monkeypatch, selector, button, device
):
    _, ui = desktop
    calls = []

    def run(action, parameters, timeout):
        assert current_thread() is not main_thread()
        calls.append((action, parameters))
        return asdict(SignalTestResult(device.source, device, 3.0, 0.5, 0.25, True))

    service = AudioDiagnosticsService()
    monkeypatch.setattr(service, "_run", run)
    monkeypatch.setattr(ui.controller, "_diagnostics", service)
    window = ui.main_window
    window.findChild(object, "sourceBoth").click()
    for index in (1, 0):
        window.findChild(object, selector).setCurrentIndex(index)
        window.findChild(QPushButton, button).click()
        qtbot.waitUntil(lambda: not ui.jobs.busy)
        assert device.name in window.findChild(object, "diagnosticsLabel").text()
    params = {"source": device.source, "duration_seconds": 3.0}
    assert calls == [("signal", dict(params, device_id=device.index)), ("signal", params)]


def test_diagnostics_accept_legacy_and_indexed_services(tmp_path):
    class Legacy:
        def devices(self):
            return (MIC,)

        def test_signal(self, source):
            return source

    class Indexed(Legacy):
        def test_signal(self, source, *, device_id=None):
            return (source, device_id)

    core = FakeApplicationController()
    legacy = ApplicationUiAdapter(core, tmp_path, diagnostics_service=Legacy())
    assert legacy.available_devices() == (MIC,)
    assert legacy.diagnose("microphone", device_id=7) == "microphone"
    indexed = ApplicationUiAdapter(core, tmp_path, diagnostics_service=Indexed())
    assert indexed.diagnose("microphone", device_id=7) == ("microphone", 7)
