"""Selection and the capture monitor. Only consume reduced application events."""

from __future__ import annotations

import math
from collections import deque

from here.ui.contract import ApplicationState, SourceMode, VisualController
from here.ui.identity import icon
from here.ui.theme import Theme
from PySide6.QtCore import QElapsedTimer, QPointF, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QFont,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
    QRadialGradient,
)
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QRadioButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

SOURCE_LABELS = {
    SourceMode.BOTH: "Micrófono + audio del sistema",
    SourceMode.MICROPHONE: "Solo micrófono",
    SourceMode.SYSTEM_AUDIO: "Solo audio del sistema",
}

STATE_LABELS = {
    ApplicationState.IDLE: "Listo para grabar",
    ApplicationState.PREPARING: "Preparando dispositivos…",
    ApplicationState.RECORDING: "Grabando",
    ApplicationState.PAUSED: "En pausa",
    ApplicationState.STOPPING: "Finalizando captura…",
    ApplicationState.PROCESSING: "Procesando sesión…",
    ApplicationState.COMPLETED: "Sesión completada",
    ApplicationState.FAILED: "La sesión terminó con un error",
    ApplicationState.CANCELLED: "Operación cancelada",
}
BUSY_STATES = {
    ApplicationState.PREPARING,
    ApplicationState.STOPPING,
    ApplicationState.PROCESSING,
}


def confirm_cancellation(
    parent: QWidget, controller: VisualController, *, processing: bool
) -> None:
    """Use the same explicit, default-safe confirmation in Capture and Halo."""
    if processing:
        states = {ApplicationState.STOPPING, ApplicationState.PROCESSING}
        title = "Cancelar procesamiento"
        message = "Se detendrá el procesamiento. El audio y la sesión recuperable se conservarán."
    else:
        states = {ApplicationState.PREPARING, ApplicationState.RECORDING, ApplicationState.PAUSED}
        title = "Cancelar grabación"
        message = "Se perderá el audio capturado y no se creará una sesión. ¿Continuar?"
    before = controller.snapshot
    if before.state not in states:
        return
    answer = QMessageBox.question(
        parent,
        title,
        message,
        QMessageBox.StandardButton.Cancel | QMessageBox.StandardButton.Yes,
        QMessageBox.StandardButton.Cancel,
    )
    # PySide can return the integer value of the button instead of the enum object.
    if answer != QMessageBox.StandardButton.Yes:
        return
    # The nested dialog event loop can outlive the operation the user saw.
    current = controller.snapshot
    if current.state not in states or current.started_at != before.started_at:
        return
    if processing:
        controller.cancel_processing()
    else:
        controller.cancel_recording()


class SourceChoice(QRadioButton):
    """A whole clickable tile with the native radio role and arrow navigation."""

    def __init__(
        self, theme: Theme, mode: SourceMode, name: str, glyph: str, title: str, hint: str
    ) -> None:
        super().__init__(title)
        self.mode = mode
        self._theme = theme
        self._hint = hint
        self._icons = (icon(glyph, theme.secondary), icon(glyph, theme.accent))
        self.setObjectName(name)
        self.setAccessibleName(title)
        self.setAccessibleDescription(hint)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(215, 115)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(158, 115)

    def hitButton(self, pos) -> bool:  # noqa: N802
        return self.rect().contains(pos)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        t = self._theme
        selected = self.isChecked()
        hover = self.underMouse() and self.isEnabled()
        with QPainter(self) as p:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setPen(QPen(QColor(t.accent if selected or hover else t.edge), 2 if selected else 1))
            p.setBrush(QColor(t.soft if selected else t.surface))
            p.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 14, 14)
            if self.hasFocus():
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(QColor(t.accent), 1.5, Qt.PenStyle.DashLine))
                p.drawRoundedRect(QRectF(self.rect()).adjusted(5, 5, -5, -5), 10, 10)
            x = 17 if self.width() >= 205 else 12
            self._icons[int(selected)].paint(p, x, 16, 25, 25)
            p.setPen(QPen(QColor(t.accent if selected else t.secondary), 1.5))
            p.setBrush(QColor(t.accent if selected else t.surface))
            center = QPointF(self.width() - x - 10, 26)
            p.drawEllipse(center, 8.5, 8.5)
            if selected:
                p.setPen(QPen(QColor(t.surface), 2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.drawLine(center + QPointF(-3.6, 0), center + QPointF(-1, 2.5))
                p.drawLine(center + QPointF(-1, 2.5), center + QPointF(4, -2.5))
            font = QFont(self.font())
            font.setPixelSize(16 if self.width() >= 205 else 14)
            font.setWeight(QFont.Weight.DemiBold)
            p.setFont(font)
            p.setPen(QColor(t.accent if selected else t.ink))
            p.drawText(x, 70, self.text())
            font.setWeight(QFont.Weight.Normal)
            font.setPixelSize(13 if self.width() >= 205 else 12)
            p.setFont(font)
            p.setPen(QColor(t.secondary))
            p.drawText(x, 92, self._hint)


class CaptureMonitor(QWidget):
    """An ornamental ribbon at rest, level-responsive only during recording."""

    def __init__(self) -> None:
        super().__init__()
        self._state = ApplicationState.IDLE
        self.saved_audio = False
        self._elapsed = QElapsedTimer()
        self._accumulated_ms = 0
        self._phase = 0.0
        self._history: deque[float] = deque(maxlen=68)
        self._timer = QTimer(self)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self._tick)
        self.setMinimumHeight(182)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(30, 20, 30, 21)
        layout.setSpacing(2)
        layout.addStretch()
        status = QHBoxLayout()
        status.setSpacing(9)
        self._dot = QLabel()
        status.addWidget(self._dot)
        self.state = QLabel()
        self.state.setObjectName("stateLabel")
        status.addWidget(self.state)
        status.addStretch()
        layout.addLayout(status)
        self.elapsed = QLabel("00:00:00")
        self.elapsed.setObjectName("elapsed")
        self.elapsed.setAccessibleDescription("Tiempo en grabación, sin pausas")
        self.elapsed.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout.addWidget(self.elapsed)
        self.source = QLabel()
        self.source.setObjectName("sourceLabel")
        self.source.setMaximumWidth(270)
        self.source.setWordWrap(True)
        self.source.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.source.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout.addWidget(self.source)
        self.level = QProgressBar()
        self.level.setObjectName("combinedAudioLevel")
        self.level.setRange(0, 100)
        self.level.setTextVisible(False)
        self.level.setAccessibleName("Nivel de audio capturado")
        self.level.setFixedSize(215, 4)
        layout.addStretch()
        layout.addWidget(self.level)

    def set_state(self, state: ApplicationState) -> None:
        previous = self._state
        if state is not previous:
            if self._elapsed.isValid():
                self._accumulated_ms += self._elapsed.elapsed()
                self._elapsed.invalidate()
            # A retry can inherit the previous session's opened_sources. Neither
            # those devices nor the current selector describe the saved file.
            if state is ApplicationState.PROCESSING:
                self.saved_audio = previous not in {
                    ApplicationState.RECORDING,
                    ApplicationState.PAUSED,
                    ApplicationState.STOPPING,
                }
            elif state in {
                ApplicationState.IDLE,
                ApplicationState.PREPARING,
                ApplicationState.RECORDING,
                ApplicationState.PAUSED,
            }:
                self.saved_audio = False
            if (
                self.saved_audio
                or state in {ApplicationState.IDLE, ApplicationState.PREPARING}
                or (state is ApplicationState.RECORDING and previous is not ApplicationState.PAUSED)
            ):
                self._accumulated_ms = 0
            if state is ApplicationState.RECORDING:
                self._elapsed.start()
        self._state = state
        self.elapsed.setVisible(not self.saved_audio)
        self.state.setText(STATE_LABELS[state])
        color = {
            ApplicationState.RECORDING: "#ff526f",
            ApplicationState.FAILED: "#ff7183",
            ApplicationState.PAUSED: "#ffc36b",
            ApplicationState.IDLE: "#70e3c6",
            ApplicationState.COMPLETED: "#70e3c6",
        }.get(state, "#b7acff")
        self._dot.setPixmap(icon("swatch", color).pixmap(14, 14))
        recording = state is ApplicationState.RECORDING
        self.setMaximumHeight(
            280 if not recording and state is not ApplicationState.PAUSED else 340
        )
        self.level.setVisible(recording)
        if not recording:
            self.level.setValue(0)
            if state is not ApplicationState.PAUSED:
                self._history.clear()
        self._sync_timer()
        self._tick()
        self.update()

    def set_level(self, level: float) -> None:
        level = min(1.0, max(0.0, level))
        # Display only. Silence alerts still receive the physical peak of each source.
        display = 0.0 if level < 0.002 else level**0.45
        self.level.setValue(round(display * 100))
        self._history.append(display)
        self.update()

    def _sync_timer(self) -> None:
        if self.isVisible() and (self._state in BUSY_STATES or self._elapsed.isValid()):
            interval = 50 if self._state in BUSY_STATES else 250
            if self._timer.interval() != interval or not self._timer.isActive():
                self._timer.start(interval)
        else:
            self._timer.stop()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._sync_timer()
        self._tick()

    def hideEvent(self, event) -> None:  # noqa: N802
        self._timer.stop()
        super().hideEvent(event)

    def _tick(self) -> None:
        ms = self._accumulated_ms + (self._elapsed.elapsed() if self._elapsed.isValid() else 0)
        minutes, seconds = divmod(ms // 1000, 60)
        self.elapsed.setText(f"{minutes // 60:02d}:{minutes % 60:02d}:{seconds:02d}")
        if self._state in BUSY_STATES:
            self._phase = (self._phase + 0.105) % math.tau
            self.update()
        else:
            self._phase = 0

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        w, h = self.width(), self.height()
        with QPainter(self) as p:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            panel = QPainterPath()
            panel.addRoundedRect(QRectF(self.rect()), 20, 20)
            p.setClipPath(panel)
            bg = QRadialGradient(w * 0.76, h * 1.18, w * 0.66)
            bg.setColorAt(0, QColor("#393074"))
            bg.setColorAt(0.66, QColor("#201e48"))
            bg.setColorAt(1, QColor("#15162e"))
            p.fillPath(panel, bg)
            left = max(305, w * 0.36)
            span = w - left
            p.setPen(QPen(QColor(213, 207, 255, 38), 1.5))
            for x in range(int(left) + 36, w, 18):
                for y in range(18, h, 18):
                    p.drawPoint(x, y)
            p.translate(left, h / 2)
            motion = math.sin(self._phase)
            gradient = QLinearGradient(0, 0, span, 0)
            for pos, color in (
                (0, "#007876ff"),
                (0.24, "#7166ff"),
                (0.5, "#bfa2ff"),
                (0.7, "#8376ff"),
                (0.9, "#71d8ff"),
                (1, "#65a7fc"),
            ):
                gradient.setColorAt(pos, QColor(color))
            if self._state in {ApplicationState.RECORDING, ApplicationState.PAUSED}:
                step = (span - 24) / 68
                p.setPen(
                    QPen(gradient, step * 0.54, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
                )
                p.setOpacity(0.48 if self._state is ApplicationState.PAUSED else 1)
                for i in range(68):
                    sample = self._history[-1 - i] if i < len(self._history) else 0
                    half = 0.5 + math.sqrt(sample) * h * 0.33
                    bar_x = (67 - i) * step
                    p.drawLine(QPointF(bar_x, -half), QPointF(bar_x, half))
                return
            p.setPen(QPen(gradient, 1.15))
            amplitude = h * (0.78 + 0.10 * motion)

            def point(x: float, y: float) -> QPointF:
                return QPointF(x * span, y * amplitude)

            for i in range(34):
                f = i / 33
                path = QPainterPath(point(0, 0))
                crest = point(0.35 + 0.08 * f, 0.16 - 0.29 * f)
                c1 = point(0.22, -0.84 + 1.04 * f)
                c2 = point(0.73 - 0.05 * f, -0.86 + 1.4 * f)
                end = point(0.84, -0.08 + 0.17 * f)
                path.cubicTo(point(0.14, 0), c1, crest)
                path.cubicTo(crest * 2 - c1, c2, end)
                path.cubicTo(end * 2 - c2, point(0.95, -0.21 * f), point(1.18, 0))
                p.setOpacity(0.27 + 0.42 * (abs(f - 0.50) * 2) ** 2)
                p.drawPath(path)
