import pytest
from here.application.models import (
    ApplicationEvent,
    ApplicationSnapshot,
    ApplicationState,
    AudioLevel,
    EventKind,
    SourceMode,
)
from here.recording.control import OpenedSource
from here.ui.assistant_card import Bubble
from here.ui.bridge import ApplicationEventBridge
from here.ui.contract import ApplicationUiAdapter
from here.ui.fake_controller import FakeApplicationController
from here.ui.silence_alert import SilenceAlertOverlay, SilenceBanner, SilenceMonitor
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMenu, QPushButton, QWidget

MIC = "microphone"
SYS = "system audio"
RECORDING = ApplicationSnapshot(ApplicationState.RECORDING)


def test_bridge_preserves_channel_levels(qtbot, tmp_path):
    core = FakeApplicationController()
    bridge = ApplicationEventBridge(ApplicationUiAdapter(core, tmp_path))
    combined: list[float] = []
    sources: list[dict[str, tuple[float, float]]] = []
    bridge.audioLevelChanged.connect(combined.append)
    bridge.sourceLevelsChanged.connect(sources.append)
    levels = {MIC: (0.4, 0.2), SYS: (0.0, 0.0)}
    core.set_source_levels(levels)
    core.set_audio_level(0.9)
    core.publish(
        ApplicationEvent(
            kind=EventKind.AUDIO_LEVEL,
            state=ApplicationState.RECORDING,
            audio_level=AudioLevel(MIC, 0.1, 0.02),
        )
    )
    bridge.close()
    assert combined == [0.4, 0.9, 0.1]
    assert sources == [levels, {MIC: (0.1, 0.02)}]


@pytest.fixture
def monitor():
    clock = [0.0]
    model = SilenceMonitor(monotonic=lambda: clock[0])
    model.update(RECORDING, SourceMode.BOTH)

    def advance(seconds):
        clock[0] += seconds
        model.tick()

    return model, advance


@pytest.mark.parametrize(("quiet", "active"), [(SYS, MIC), (MIC, SYS)])
def test_channels_escalate_independently(monitor, quiet, active):
    model, advance = monitor
    assert not model.active_alerts()
    for tier in range(1, 4):
        advance(60)
        model.record_levels({quiet: (0.0003, 0.0003), active: (0.15, 0)})
        (alert,) = model.active_alerts()
        assert (alert.source, alert.tier, alert.silent_seconds) == (quiet, tier, 60 * tier)
        assert model.channels[active].silent_seconds == 0


def test_staggered_alerts_mute_and_reset(monitor):
    model, advance = monitor
    advance(70)
    model.record_levels({MIC: (0.006, 0)})
    advance(65)
    assert [(a.source, a.tier) for a in model.active_alerts()] == [(SYS, 2), (MIC, 1)]
    model.mute_channel(SYS)
    advance(60)
    assert [a.source for a in model.active_alerts()] == [MIC]
    model.record_levels({SYS: (0.003, 0.002)})
    assert not model.channels[SYS].muted
    assert model.channels[SYS].tier == 0
    assert model.active_alerts()[0].silent_seconds == 125
    advance(60)
    model.channel_switched(MIC)
    assert [a.source for a in model.active_alerts()] == [SYS]


def test_pause_resume_stop(monitor):
    model, advance = monitor
    advance(65)
    model.mute_channel(MIC)
    model.update(ApplicationSnapshot(ApplicationState.PAUSED), SourceMode.BOTH)
    advance(500)
    assert not model.active_alerts()
    model.update(RECORDING, SourceMode.BOTH)
    advance(55)
    (alert,) = model.active_alerts()
    assert alert.silent_seconds == 120
    model.update(ApplicationSnapshot(ApplicationState.STOPPING), SourceMode.BOTH)
    assert not model.channels
    model.update(RECORDING, SourceMode.MICROPHONE)
    advance(60)
    assert [a.source for a in model.active_alerts()] == [MIC]


def test_widgets_escalate_follow_and_switch(qtbot, monitor):
    model, advance = monitor
    model.update(
        ApplicationSnapshot(
            ApplicationState.RECORDING, opened_sources=(OpenedSource(SYS, "PC", 4, 48000, 2),)
        ),
        SourceMode.BOTH,
    )
    halo = QWidget()
    halo.setFixedSize(72, 72)
    halo.move(300, 460)
    halo.show()
    overlay = SilenceAlertOverlay(halo)
    bubble = Bubble(halo)
    banner = SilenceBanner()
    for widget in (halo, overlay, banner):
        qtbot.addWidget(widget)
    assert overlay.windowFlags() & Qt.WindowType.WindowDoesNotAcceptFocus
    width = height = 0
    for tier, color in enumerate(("#f59e0b", "#ef4444", "#ff2e43"), 1):
        advance(60)
        for view in (overlay, banner):
            view.set_alerts(model.active_alerts())
            if view is overlay and tier == 1:
                assert not view.isVisible()
                assert not view.visible_sources
                continue
            assert view.isVisible()
            assert view.current_tier == tier
            assert view.visible_sources == (SYS,)
            assert color in view.styleSheet()
        if tier == 1:
            continue
        assert overlay.width() > width and overlay.height() > height
        width, height = overlay.width(), overlay.height()
        assert overlay.geometry().bottom() < halo.geometry().top()
    x = overlay.x()
    halo.move(340, 460)
    qtbot.waitUntil(lambda: overlay.x() != x)
    bubble.setGeometry(100, 370, 230, 200)
    bubble.show()
    assert overlay.geometry().bottom() < bubble.geometry().top()
    assert overlay._pulse.isActive()
    button = next(
        b
        for b in overlay.findChildren(QPushButton)
        if b.text().startswith("Cambiar") and b.isVisible()
    )
    button.click()
    menu = overlay.findChild(QMenu)
    assert menu is not None
    with qtbot.waitSignal(overlay.switchRequested) as signal:
        menu.actions()[0].trigger()
    assert signal.args == [SYS, None]
    with qtbot.waitSignal(overlay.devicesRefreshRequested):
        menu.actions()[-1].trigger()
    model.update(ApplicationSnapshot(ApplicationState.PAUSED), SourceMode.BOTH)
    for view in (overlay, banner):
        view.set_alerts(model.active_alerts())
        assert not view.isVisible()
        assert not view._pulse.isActive()


@pytest.mark.parametrize("size", [800, 320])
def test_alert_stays_within_screen(qtbot, monitor, monkeypatch, size):
    from types import SimpleNamespace

    from PySide6.QtCore import QRect

    model, advance = monitor
    advance(181)
    bounds = QRect(0, 0, size, size)
    halo = QWidget()
    qtbot.addWidget(halo)
    monkeypatch.setattr(halo, "screen", lambda: SimpleNamespace(availableGeometry=lambda: bounds))
    halo.setGeometry(size // 2 - 36, size // 2 - 36, 72, 72)
    halo.show()
    bubble = Bubble(halo)
    bubble.setGeometry(160, 50, 480, 600)
    bubble.show()
    alert = SilenceAlertOverlay(halo)
    alert.set_alerts(model.active_alerts())
    assert bounds.adjusted(8, 8, -8, -8).contains(alert.frameGeometry())


@pytest.mark.parametrize("destroy", ["bubble", "halo"])
def test_alert_deletion_while_visible(qtbot, monitor, destroy):
    from shiboken6 import delete, isValid

    model, advance = monitor
    advance(181)
    halo = QWidget()
    halo.show()
    bubble = Bubble(halo)
    bubble.show()
    alert = SilenceAlertOverlay(halo)
    alert.set_alerts(model.active_alerts())
    assert alert._pulse.isActive()
    try:
        if destroy == "halo":
            delete(halo)
            alert._anchor()
            if isValid(alert):
                assert not alert.isVisible() and not alert._pulse.isActive()
        else:
            for _ in range(2):
                assert bubble in alert._bubbles
                delete(bubble)
                alert._anchor()
                assert not alert._bubbles and not alert._closed
                assert alert.isVisible() and alert._pulse.isActive()
                alert.set_alerts(())
                assert not alert.isVisible()
                bubble = Bubble(halo)
                bubble.show()
                alert.set_alerts(model.active_alerts())
                assert alert.isVisible() and alert._pulse.isActive()
    finally:
        if isValid(halo):
            delete(halo)


def test_desktop_exit_shuts_down_visible_alert(
    owned_desktops, qtbot, qapp, tmp_path, monkeypatch, monitor
):
    from here.ui.app import HereDesktop

    monkeypatch.setattr(type(qapp), "quit", staticmethod(lambda: None))
    desktop = HereDesktop(qapp, ApplicationUiAdapter(FakeApplicationController(), tmp_path))
    qtbot.waitUntil(lambda: not desktop.jobs.busy)
    model, advance = monitor
    advance(181)
    alert = desktop.silence_overlay
    alert.set_alerts(model.active_alerts())
    assert alert.isVisible()
    desktop.request_exit()
    assert not alert.isVisible() and not alert._pulse.isActive()
    assert alert._closed
