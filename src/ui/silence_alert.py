"""Independent silence clocks and their two capture views."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from math import sin

from here.ui.assistant_card import Bubble
from here.ui.contract import (
    ApplicationSnapshot,
    ApplicationState,
    AudioDeviceInfo,
    OpenedSource,
    SourceMode,
)
from PySide6.QtCore import QEvent, QObject, QPoint, Qt, QTimer, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QMenu, QPushButton, QVBoxLayout, QWidget

MIC = "microphone"
SYSTEM = "system audio"


def active_sources(snapshot: ApplicationSnapshot, mode: SourceMode) -> tuple[str, ...]:
    if snapshot.opened_sources:
        return tuple(item.label for item in snapshot.opened_sources if item.label in (MIC, SYSTEM))
    return {
        SourceMode.BOTH: (MIC, SYSTEM),
        SourceMode.MICROPHONE: (MIC,),
        SourceMode.SYSTEM_AUDIO: (SYSTEM,),
    }[mode]


@dataclass
class ChannelSilenceAlert:
    source: str
    device_name: str = ""
    silent_seconds: float = 0.0
    tier: int = 0
    muted: bool = False


class SilenceMonitor:
    def __init__(
        self,
        monotonic: Callable[[], float] = time.monotonic,
        *,
        tier1_seconds: float = 60,
        tier2_seconds: float = 120,
        tier3_seconds: float = 180,
    ):
        self._clock = monotonic
        self._last = monotonic()
        self._thresholds = (tier1_seconds, tier2_seconds, tier3_seconds)
        self._state = ApplicationState.IDLE
        self.channels: dict[str, ChannelSilenceAlert] = {}

    def tick(self) -> None:
        now = self._clock()
        elapsed = now - self._last
        self._last = now
        if self._state is ApplicationState.RECORDING:
            for channel in self.channels.values():
                channel.silent_seconds += elapsed
                channel.tier = sum(channel.silent_seconds >= t for t in self._thresholds)

    def update(self, snapshot: ApplicationSnapshot, mode: SourceMode = SourceMode.BOTH) -> None:
        self.tick()
        self._state = snapshot.state
        if self._state not in (ApplicationState.RECORDING, ApplicationState.PAUSED):
            self.channels.clear()
            return
        names = {item.label: item.device_name for item in snapshot.opened_sources}
        self.channels = {
            source: self.channels.get(source) or ChannelSilenceAlert(source)
            for source in active_sources(snapshot, mode)
        }
        for source, channel in self.channels.items():
            channel.device_name = names.get(source, "")

    def record_levels(self, levels: dict[str, tuple[float, float]]) -> None:
        if self._state is ApplicationState.RECORDING:
            self.tick()
            for source, (peak, rms) in levels.items():
                if peak >= 0.006 or rms >= 0.002:
                    self._reset(source)

    def channel_switched(self, source: str) -> None:
        self.tick()
        self._reset(source)

    def _reset(self, source: str) -> None:
        if channel := self.channels.get(source):
            channel.silent_seconds = 0
            channel.tier = 0
            channel.muted = False

    def mute_channel(self, source: str) -> None:
        if channel := self.channels.get(source):
            channel.muted = True

    def active_alerts(self) -> tuple[ChannelSilenceAlert, ...]:
        if self._state is not ApplicationState.RECORDING:
            return ()
        return tuple(
            sorted(
                (replace(c) for c in self.channels.values() if c.tier and not c.muted),
                key=lambda c: (c.tier, c.silent_seconds),
                reverse=True,
            )
        )


def populate_device_menu(
    menu: QMenu,
    source: str,
    devices: tuple[AudioDeviceInfo, ...],
    opened_sources: tuple[OpenedSource, ...],
    switch: Callable[[str, int | None], None],
    refresh: Callable[[], None] | None = None,
) -> None:
    active = next((s for s in opened_sources if s.label == source), None)
    options: list[tuple[str, int | None]] = [("Predeterminado del sistema", None)]
    for device in devices:
        if device.source == source:
            suffix = " (predeterminado)" if getattr(device, "is_default", False) else ""
            options.append((device.name.replace("&", "&&") + suffix, device.index))
    for name, index in options:
        action = menu.addAction(name)
        action.setCheckable(True)
        action.setChecked(index == (active.device_index if active else None))
        action.setData(index)
        action.triggered.connect(lambda checked=False, i=index: switch(source, i))
    if refresh is not None:
        menu.addSeparator()
        menu.addAction("Actualizar lista").triggered.connect(refresh)


def _message(alert: ChannelSilenceAlert) -> tuple[str, str]:
    mic = alert.source == MIC
    label = "Micrófono" if mic else "Audio del sistema"
    duration = f" · {max(1, int(alert.silent_seconds // 60))} min"
    if alert.tier == 1:
        return label + " en silencio" + duration, ""
    if alert.tier == 2:
        return label + " sin señal" + duration, (
            "Revisá el micrófono" if mic else "Revisá el dispositivo de salida"
        )
    target = "MICRÓFONO" if mic else "SISTEMA"
    device = "del micrófono" if mic else "de la PC"
    return (
        f"¡SIN AUDIO EN {target}!" + duration,
        f"No se está grabando audio {device}. Cambiá el dispositivo ahora.",
    )


class SilenceBanner(QFrame):
    switchRequested = Signal(str, object)
    muteRequested = Signal(str)
    devicesRefreshRequested = Signal()

    def __init__(self, parent: QWidget | None = None, flags: Qt.WindowType = Qt.WindowType.Widget):
        super().__init__(parent, flags)
        self._devices: tuple[AudioDeviceInfo, ...] = ()
        self._opened: tuple[OpenedSource, ...] = ()
        self.current_tier = 0
        self.visible_sources: tuple[str, ...] = ()
        self._display: tuple = ()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self._panel = QFrame()
        self._panel.setObjectName("silencePanel")
        outer.addWidget(self._panel)
        self._rows = QVBoxLayout(self._panel)
        self._pulse = QTimer(self, interval=100)
        self._pulse.timeout.connect(self._pulse_border)
        self.hide()

    def set_available_devices(self, devices: tuple[AudioDeviceInfo, ...]) -> None:
        self._devices = devices

    def set_opened_sources(self, opened_sources: tuple[OpenedSource, ...]) -> None:
        self._opened = opened_sources

    def _menu(self, button: QPushButton, source: str) -> None:
        menu = QMenu(button)
        populate_device_menu(
            menu,
            source,
            self._devices,
            self._opened,
            self.switchRequested.emit,
            self.devicesRefreshRequested.emit,
        )
        menu.aboutToHide.connect(menu.deleteLater)
        menu.popup(button.mapToGlobal(QPoint(0, button.height())))

    def _add_row(self, alert: ChannelSilenceAlert) -> None:
        row = QWidget()
        layout = QVBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        title, subtitle = _message(alert)
        label = QLabel(title)
        label.setToolTip(alert.device_name)
        label.setWordWrap(True)
        layout.addWidget(label)
        if subtitle:
            detail = QLabel(subtitle)
            detail.setObjectName("silenceDetail")
            detail.setWordWrap(True)
            layout.addWidget(detail)
        actions = QHBoxLayout()
        layout.addLayout(actions)
        switch = QPushButton("Cambiar" if alert.tier == 1 else "Cambiar dispositivo")
        mute = QPushButton("Ignorar" if alert.tier == 3 else "×")
        mute.setAccessibleName("Ignorar aviso de " + title)
        switch.clicked.connect(lambda: self._menu(switch, alert.source))
        mute.clicked.connect(lambda: self.muteRequested.emit(alert.source))
        actions.addWidget(switch)
        actions.addStretch()
        actions.addWidget(mute)
        self._rows.addWidget(row)
        row.show()

    def _pulse_border(self) -> None:
        green = int(70 + 24 * sin(time.monotonic() * 3))
        self._panel.setStyleSheet(
            f"QFrame#silencePanel {{border-color:rgb(255,{green},{green + 20});}}"
        )

    def hideEvent(self, event):
        self._pulse.stop()
        for menu in self.findChildren(QMenu):
            menu.close()
        super().hideEvent(event)

    def showEvent(self, event):
        super().showEvent(event)
        if self.current_tier == 3:
            self._pulse.start()

    def set_alerts(self, alerts: tuple[ChannelSilenceAlert, ...]) -> None:
        display = tuple(
            (a.source, a.device_name, a.tier, int(a.silent_seconds // 60)) for a in alerts
        )
        if display == self._display:
            return
        self._display = display
        self.visible_sources = tuple(a.source for a in alerts)
        self.current_tier = tier = max((a.tier for a in alerts), default=0)
        self._pulse.stop()
        self._panel.setStyleSheet("")
        while item := self._rows.takeAt(0):
            row = item.widget()
            assert row is not None
            row.hide()
            row.deleteLater()
        if not tier:
            self.hide()
            return
        width, border, color, bg, size, weight, padding = {
            1: (290, 1.5, "#f59e0b", "#2b1e0e", 12, 500, 8),
            2: (350, 2, "#ef4444", "#421318", 14, 600, 12),
            3: (420, 3, "#ff2e43", "#660c18", 16, 700, 16),
        }[tier]
        self._rows.setContentsMargins(padding, padding, padding, padding)
        self.setStyleSheet(f"""
            QFrame#silencePanel {{ background:{bg}; border:{border}px solid {color};
                                   border-radius:12px; }}
            QLabel {{ color:white; background:transparent;
                      font-size:{size}px; font-weight:{weight}; }}
            QLabel#silenceDetail {{font-size:{size - 1}px; font-weight:400;}}
            QPushButton {{background:{color}; color:#160b06; border:none; border-radius:5px;
                        padding:4px 9px; font-size:{size}px; font-weight:600;}}
            QPushButton:hover {{background:white;}}
        """)
        for alert in alerts:
            self._add_row(alert)
        if self.windowFlags() & Qt.WindowType.Tool == Qt.WindowType.Tool:
            self.setFixedWidth(width)
            self._rows.activate()
            self.setFixedHeight(self._panel.heightForWidth(width))
        self.show()
        if tier == 3 and self.isVisible():
            self._pulse.start()


class SilenceAlertOverlay(SilenceBanner):
    def __init__(self, overlay: QWidget):
        super().__init__(
            overlay,
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowDoesNotAcceptFocus,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self._halo = overlay
        overlay.installEventFilter(self)

    def set_alerts(self, alerts: tuple[ChannelSilenceAlert, ...]) -> None:
        previous = self._display
        super().set_alerts(alerts)
        if alerts and previous != self._display:
            for bubble in self._halo.findChildren(Bubble):
                bubble.installEventFilter(self)
            self._anchor()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if self.isVisible() and event.type() in (
            QEvent.Type.Move,
            QEvent.Type.Resize,
            QEvent.Type.Show,
            QEvent.Type.Hide,
        ):
            self._anchor()
        return super().eventFilter(watched, event)

    def _anchor(self) -> None:
        rect = self._halo.frameGeometry()
        bounds = self._halo.screen().availableGeometry()
        x = max(
            bounds.left(),
            min(rect.center().x() - self.width() // 2, bounds.right() - self.width() + 1),
        )
        for bubble in self._halo.findChildren(Bubble):
            if bubble.isVisible():
                rect = rect.united(bubble.frameGeometry())
        above = rect.top() - self.height() - 8
        if above >= bounds.top():
            self.move(x, above)
            return
        below = rect.bottom() + 8
        if below + self.height() > bounds.bottom() + 1:
            # A tall assistant card may span both vertical candidates.
            for side in (rect.right() + 8, rect.left() - self.width() - 8):
                if bounds.left() <= side <= bounds.right() - self.width() + 1:
                    y = self._halo.frameGeometry().center().y() - self.height() // 2
                    self.move(side, max(bounds.top(), min(y, bounds.bottom() - self.height() + 1)))
                    return
        self.move(x, below)
