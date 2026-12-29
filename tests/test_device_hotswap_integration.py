"""Real capture controller through the Qt bridge, with synthetic PCM only."""

from itertools import count
from typing import cast

import numpy as np
import pytest
from here.application import ApplicationState, HereApplicationController, StartRequest
from here.application.contracts import LivePipeline
from here.application.controller import BlockSink
from here.application.models import ApplicationEvent
from here.application.processing import SessionProcessor
from here.memory.service import MemoryService
from here.recording.control import OpenedSource
from here.recording.diagnostics import AudioDeviceInfo
from here.ui.app import HereDesktop
from here.ui.contract import ApplicationUiAdapter
from here.ui.silence_alert import MIC, SYSTEM, SilenceMonitor
from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import QApplication, QPushButton
from test_application_controller import FakeCapture, FakeLive, FakeProcessor
from test_device_switching_ui import action


class Capture(FakeCapture):
    sink: BlockSink
    on_sources_changed = None
    opened_sources = (
        OpenedSource(MIC, "Mic", 1, 48000, 1),
        OpenedSource(SYSTEM, "PC", 2, 48000, 2),
    )

    def switch_device(self, source, device_id):
        assert (source, device_id) == (SYSTEM, 44)
        self.opened_sources = (self.opened_sources[0], OpenedSource(SYSTEM, "HDMI", 44, 48000, 2))
        return self.opened_sources

    def send(self, source, audible=True):
        channels = 1 if source == MIC else 2
        tone = 16000 * np.sin(2 * np.pi * 440 * np.arange(1024) / 48000)
        pcm = np.repeat((tone * audible).astype(np.int16)[:, None], channels, axis=1)
        self.sink(source, pcm, 48000, channels)

    def wait(self, timeout=None):
        return super().wait(timeout or 15)


@pytest.fixture
def recording(owned_desktops, qtbot, qapp, tmp_path):
    capture = Capture()
    live = FakeLive()
    processor = FakeProcessor(tmp_path / "saved")
    processor.release.set()

    def factory(request, sink):
        capture.sink = sink
        return capture

    class Diagnostics:
        def available_devices(self, *, during_capture):
            return (AudioDeviceInfo(SYSTEM, "HDMI", 44, 48000, 2),)

    core = HereApplicationController(
        capture_factory=factory,
        memory_service=MemoryService(tmp_path / "library"),
        live_factory=lambda *args: cast(LivePipeline, live),
        processor=cast(SessionProcessor, processor),
        monotonic=count(1).__next__,
    )
    sessions = tmp_path / "sessions"
    adapter = ApplicationUiAdapter(core, sessions, diagnostics_service=Diagnostics())
    settings = QSettings(str(tmp_path / "here.ini"), QSettings.Format.IniFormat)
    ui = HereDesktop(qapp, adapter, settings=settings)
    qtbot.waitUntil(lambda: not ui.jobs.busy)
    now = [0]
    ui.silence_monitor = SilenceMonitor(monotonic=lambda: now[0])
    levels: list[dict[str, tuple[float, float]]] = []
    ui.bridge.sourceLevelsChanged.connect(levels.append)

    def send(source, audible=True):
        before = len(levels)
        capture.send(source, audible)
        qtbot.waitUntil(lambda: len(levels) > before)
        return levels[-1]

    core.start(StartRequest(output_dir=sessions))
    try:
        qtbot.waitUntil(lambda: ui.main_window.snapshot.state is ApplicationState.RECORDING)
        yield core, ui, now, send, live
    finally:
        if core.snapshot.state is ApplicationState.RECORDING:
            core.stop()
        core.wait_until_terminal(5)


@pytest.mark.parametrize("silent_blocks", [False, True])
def test_channel_silence_escalates_and_recovers(recording, silent_blocks):
    core, ui, now, send, live = recording
    views = (ui.silence_overlay, ui.main_window._silence_banner)
    for tier in (1, 2, 3):
        now[0] = tier * 60 + 1
        levels = send(MIC)
        assert levels[MIC][1] > 0.1
        if silent_blocks:
            levels = send(SYSTEM, False)
            assert levels[SYSTEM] == (0.0, 0.0)
            assert MIC not in levels
        ui._update_silence()
        assert ui.silence_monitor.channels[MIC].tier == 0
        for view in views:
            if view is ui.silence_overlay and tier == 1:
                assert not view.visible_sources and not view.isVisible()
                continue
            assert not view.isHidden()
            assert view.visible_sources == (SYSTEM,)
            assert view.current_tier == tier
    send(SYSTEM)
    assert all(not view.visible_sources for view in views)
    assert ui.silence_monitor.channels[SYSTEM].tier == 0


def test_missing_microphone_is_not_refreshed_by_system(recording):
    _, ui, now, send, _ = recording
    send(MIC)
    for second in range(1, 62):
        now[0] = second
        send(SYSTEM)
        ui._update_silence()
    assert ui.silence_monitor.channels[MIC].tier == 1
    assert ui.main_window._silence_banner.visible_sources == (MIC,)
    assert not ui.silence_overlay.isVisible()
    send(MIC)
    assert not ui.main_window._silence_banner.visible_sources
    assert ui.main_window._silence_banner.isHidden()


def test_short_pulses_survive_zero_blocks_in_same_window(recording, monkeypatch):
    core, ui, now, send, _ = recording
    monkeypatch.setattr(core, "_monotonic", lambda: now[0] + 10)
    for second in range(0, 62, 2):
        now[0] = second
        send(SYSTEM)
        now[0] += 0.021
        core._capture.send(MIC)
        now[0] += 0.021
        core._capture.send(MIC, False)
        now[0] += 0.04
        levels = send(SYSTEM)
        ui._update_silence()
    assert ui.silence_monitor.channels[MIC].tier == 0
    assert levels[MIC][1] > 0.1


@pytest.mark.parametrize("route", ["alert", "halo", "capture"])
def test_switch_while_recording_preserves_pipeline(recording, qtbot, route):
    core, ui, now, send, live = recording
    send(SYSTEM, False)
    now[0] = 121
    send(MIC)
    ui._update_silence()
    assert ui.silence_overlay.visible_sources == (SYSTEM,)
    if route == "alert":
        buttons = ui.silence_overlay.findChildren(QPushButton)
        next(b for b in buttons if b.text() == "Cambiar dispositivo").click()
        menu = QApplication.activePopupWidget()
        assert menu is not None
        action(menu, "HDMI").trigger()
        menu.close()
    elif route == "halo":
        menu = ui.overlay.build_context_menu()
        devices = action(menu, "Cambiar dispositivo").menu()
        action(action(devices, "Audio del sistema").menu(), "HDMI").trigger()
    else:
        box = ui.main_window.findChild(object, "liveSystemSelector")
        qtbot.keyClick(box, Qt.Key.Key_Down)
    qtbot.waitUntil(lambda: not ui.jobs.busy and core.snapshot.opened_sources[1].device_index == 44)
    assert ui.main_window.snapshot.opened_sources == core.snapshot.opened_sources
    assert ui.silence_monitor.channels[SYSTEM].silent_seconds == 0
    assert not ui.silence_overlay.visible_sources
    before = len(live.blocks)
    send(SYSTEM)
    assert len(live.blocks) == before + 1 and live.blocks[-1][0] == SYSTEM
    assert not live.aborted
    core.stop()
    qtbot.waitUntil(lambda: core.snapshot.state is ApplicationState.COMPLETED)


def test_controller_reconciles_late_hardware_switch(tmp_path, monkeypatch):
    import pytest
    import test_isolated_capture as isolated
    from here.application import (
        ApplicationState,
        EventKind,
        HereApplicationController,
        StartRequest,
    )
    from here.application.models import SourceMode
    from here.recording.isolated import WindowsRecordingHandle
    from test_application_controller import FakeLive, FakeProcessor, wait_for_state

    backend = isolated.FAKE_BACKEND.replace(
        "    def open(self, **kwargs):",
        """
    def get_device_info_by_index(self, index):
        return dict(self.get_default_input_device_info(), index=index)
    def open(self, **kwargs):
        if kwargs["input_device_index"] == 12:
            marker("opening").touch()
            while not marker("release").exists(): time.sleep(0.01)
""",
    )
    monkeypatch.setattr(isolated, "FAKE_BACKEND", backend)
    launch, _ = isolated.factory(tmp_path)
    release = tmp_path / "fake_hardware.release"
    handles = []

    def capture(request, sink):
        handle = WindowsRecordingHandle(
            "microphone", sessions_root=tmp_path, helper_factory=launch, block_sink=sink
        )
        switch = handle.switch_device
        monkeypatch.setattr(handle, "switch_device", lambda *args: switch(*args, timeout=0.1))
        handles.append(handle)
        return handle

    processor = FakeProcessor(tmp_path / "saved")
    processor.release.set()
    core = HereApplicationController(
        capture_factory=capture,
        live_factory=lambda *_: cast(LivePipeline, FakeLive()),
        processor=cast(SessionProcessor, processor),
    )
    events: list[ApplicationEvent] = []
    core.subscribe(events.append)
    core.start(StartRequest(output_dir=tmp_path, source_mode=SourceMode.MICROPHONE))
    try:
        wait_for_state(core, ApplicationState.RECORDING, timeout=10)
        assert core.snapshot.opened_sources[0].device_index == 7
        with pytest.raises(TimeoutError, match="Timed out switching audio device"):
            core.switch_device("microphone", 12)
        isolated.wait_for(lambda: (tmp_path / "fake_hardware.opening").exists())
        assert core.snapshot.opened_sources[0].device_index == 7
        release.touch()
        isolated.wait_for(lambda: handles[0].opened_sources[0].device_index == 12)
        isolated.wait_for(lambda: core.snapshot.opened_sources == handles[0].opened_sources)
        isolated.wait_for(
            lambda: any(
                event.kind is EventKind.STATE_CHANGED
                and event.details.get("device_switched") == "microphone"
                for event in events
            )
        )
        assert core.snapshot.state is ApplicationState.RECORDING
        assert core._events[-1].details["device_id"] == 12
    finally:
        release.touch()
        if core.snapshot.state is ApplicationState.RECORDING:
            core.stop()
        core.wait_until_terminal(10)


def test_newer_hardware_reply_wins_over_waking_switch_job(recording, qtbot, monkeypatch):
    core, ui, now, send, _ = recording
    capture = core._capture
    earlier = (capture.opened_sources[0], OpenedSource(SYSTEM, "HDMI", 44, 48000, 2))
    latest = (earlier[0], OpenedSource(SYSTEM, "USB", 45, 48000, 2))

    def switch(source, device_id):
        # A timed-out switch completed after this reply but before the caller woke.
        capture.opened_sources = latest
        capture.on_sources_changed(source, latest)
        return earlier

    monkeypatch.setattr(capture, "switch_device", switch)
    ui.overlay.deviceSwitchRequested.emit(SYSTEM, 44)
    qtbot.waitUntil(lambda: not ui.jobs.busy)
    assert core.snapshot.opened_sources == latest
    assert ui.main_window.snapshot.opened_sources == latest
