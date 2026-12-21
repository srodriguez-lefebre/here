"""Transparent, frameless live-logo overlay."""

from __future__ import annotations

from collections.abc import Callable
from math import isfinite, sqrt

from here.ui.capture import confirm_cancellation
from here.ui.contract import (
    ApplicationSnapshot,
    ApplicationState,
    AudioDeviceInfo,
    SourceMode,
    VisualController,
)
from here.ui.halo import HALO_SIZE, draw_halo, halo_frame
from here.ui.identity import icon
from here.ui.preferences import VisualPreferences
from here.ui.silence_alert import active_sources, populate_device_menu
from here.ui.theme import desktop_theme
from PySide6.QtCore import (
    QElapsedTimer,
    QMetaMethod,
    QPoint,
    QPointF,
    QRectF,
    Qt,
    QTimer,
    Signal,
    Slot,
)
from PySide6.QtGui import (
    QAction,
    QCloseEvent,
    QColor,
    QContextMenuEvent,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPen,
)
from PySide6.QtWidgets import QApplication, QMenu, QStyle, QWidget

TERMINAL_DURATION_MS = 3000
CANCELLED_DURATION_MS = 1800

_CAPTIONS = {
    ApplicationState.IDLE: "En espera",
    ApplicationState.PREPARING: "Preparando",
    ApplicationState.RECORDING: "Grabando",
    ApplicationState.PAUSED: "En pausa",
    ApplicationState.STOPPING: "Finalizando",
    ApplicationState.PROCESSING: "Procesando",
    ApplicationState.COMPLETED: "Completada",
    ApplicationState.FAILED: "Hubo un error",
    ApplicationState.CANCELLED: "Cancelada",
}


class LiveLogoOverlay(QWidget):
    """One visual object that reflects capture, processing, and outcomes."""

    restoreRequested = Signal()
    deviceSwitchRequested = Signal(str, object)
    devicesRefreshRequested = Signal()
    highlightRequested = Signal()
    assistantRequested = Signal()
    assistantToggleRequested = Signal(bool)
    terminalDisplayFinished = Signal()

    def __init__(
        self,
        controller: VisualController,
        preferences: VisualPreferences,
    ) -> None:
        super().__init__(None)
        self._controller = controller
        self.source_mode = SourceMode.BOTH
        self._available_devices: tuple[AudioDeviceInfo, ...] = ()
        self.assistance_active: Callable[[], bool] | None = None
        self._preferences = preferences
        self._snapshot = ApplicationSnapshot()
        self._level = 0.0
        self._target_level = 0.0
        self._last_sample = QElapsedTimer()
        self._phase = 0.0
        self._press_global: QPoint | None = None
        self._window_at_press: QPoint | None = None
        self._dragged = False

        self.setObjectName("liveLogoOverlay")
        self.setFixedSize(HALO_SIZE, HALO_SIZE)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._animation_timer = QTimer(self)
        self._animation_timer.setInterval(33)
        self._animation_timer.timeout.connect(self._animate)

        self._terminal_timer = QTimer(self)
        self._terminal_timer.setSingleShot(True)
        self._terminal_timer.timeout.connect(self._finish_terminal_display)

        self._preferences.indicatorChanged.connect(self.update)
        self.set_snapshot(controller.snapshot)

    @property
    def snapshot(self) -> ApplicationSnapshot:
        return self._snapshot

    @property
    def animation_timer(self) -> QTimer:
        return self._animation_timer

    @property
    def terminal_timer(self) -> QTimer:
        return self._terminal_timer

    @Slot(object)
    def set_snapshot(self, snapshot: ApplicationSnapshot) -> None:
        previous = self._snapshot.state
        self._snapshot = snapshot
        state = snapshot.state

        self.setAccessibleName(f"Here · {_CAPTIONS[state]}")
        self.setToolTip(
            f"{_CAPTIONS[state]} · Clic para abrir Here"
            + (
                " · Clic derecho para ver acciones"
                if state
                in {
                    ApplicationState.RECORDING,
                    ApplicationState.PAUSED,
                    ApplicationState.PROCESSING,
                    ApplicationState.STOPPING,
                }
                else ""
            )
        )
        if not _is_active_overlay_state(previous) and _is_active_overlay_state(state):
            self.reset_position()

        self._terminal_timer.stop()
        if _is_active_overlay_state(state):
            self.show()
            if state is ApplicationState.PAUSED:
                self._animation_timer.stop()
            elif previous is not state:
                self._animation_timer.start()
        elif state in {ApplicationState.COMPLETED, ApplicationState.FAILED} or (
            state is ApplicationState.CANCELLED and snapshot.recoverable
        ):
            self.show()
            self._animation_timer.stop()
            duration = (
                CANCELLED_DURATION_MS
                if state is ApplicationState.CANCELLED
                else TERMINAL_DURATION_MS
            )
            self._terminal_timer.start(duration)
        elif state is ApplicationState.CANCELLED:
            # Destructive recording cancellation leaves no session and has no
            # terminal symbol. The signal still completes the hidden-window
            # lifecycle immediately.
            self._animation_timer.stop()
            self.hide()
            self.terminalDisplayFinished.emit()
        else:
            self._animation_timer.stop()
            self.hide()

        if state is not ApplicationState.RECORDING:
            self._level = 0.0
            self._target_level = 0.0
            self._last_sample.invalidate()
        self.update()

    @Slot(float)
    def set_audio_level(self, level: float) -> None:
        if self._snapshot.state is ApplicationState.RECORDING:
            self._target_level = min(1.0, max(0.0, level)) if isfinite(level) else 0.0
            self._last_sample.start()
            if self._target_level > 0 and not self._animation_timer.isActive():
                self._animation_timer.start()

    @Slot()
    def focus_for_restore(self) -> None:
        """Take focus only when the user explicitly switches to the indicator."""
        if self.isVisible():
            self.raise_()
            self.activateWindow()
            self.setFocus(Qt.FocusReason.OtherFocusReason)

    def reset_position(self) -> None:
        """Place every new session at the lower-right; never persist drag position."""

        app = QApplication.instance()
        if app is None:
            return
        screen = QApplication.screenAt(self.cursor().pos()) or QApplication.primaryScreen()
        if screen is None:
            return
        available = screen.availableGeometry()
        margin = 24
        self.move(
            available.right() - self.width() - margin + 1,
            available.bottom() - self.height() - margin + 1,
        )

    def set_available_devices(self, devices: tuple[AudioDeviceInfo, ...]) -> None:
        self._available_devices = devices

    def build_context_menu(self) -> QMenu:
        """Build the state-specific menu; exposed to enable headless verification."""

        menu = QMenu(self)
        state = self._snapshot.state
        style = self.style()
        if state in {ApplicationState.RECORDING, ApplicationState.PAUSED}:
            stop_action = QAction(
                style.standardIcon(QStyle.StandardPixmap.SP_MediaStop),
                "Detener y guardar",
                menu,
            )
            stop_action.setObjectName("stopAndSaveAction")
            stop_action.triggered.connect(self._controller.stop_and_process)
            menu.addAction(stop_action)

            if state is ApplicationState.PAUSED:
                pause_action = QAction(
                    style.standardIcon(QStyle.StandardPixmap.SP_MediaPlay),
                    "Reanudar",
                    menu,
                )
                pause_action.triggered.connect(self._controller.resume_recording)
            else:
                pause_action = QAction(
                    style.standardIcon(QStyle.StandardPixmap.SP_MediaPause),
                    "Pausar",
                    menu,
                )
                pause_action.triggered.connect(self._controller.pause_recording)
            pause_action.setObjectName("pauseResumeAction")
            menu.addAction(pause_action)
            if self._available_devices or self.isSignalConnected(
                QMetaMethod.fromSignal(self.deviceSwitchRequested)
            ):
                devices = menu.addMenu("Cambiar dispositivo")
                for source in active_sources(self._snapshot, self.source_mode):
                    title = "Micrófono" if source == "microphone" else "Audio del sistema"
                    populate_device_menu(
                        devices.addMenu(title),
                        source,
                        self._available_devices,
                        self._snapshot.opened_sources,
                        self.deviceSwitchRequested.emit,
                    )
                devices.addSeparator()
                devices.addAction("Actualizar dispositivos").triggered.connect(
                    self.devicesRefreshRequested
                )

            cancel_action = QAction(
                style.standardIcon(QStyle.StandardPixmap.SP_TrashIcon),
                "Cancelar grabación",
                menu,
            )
            cancel_action.setObjectName("cancelRecordingAction")
            cancel_action.triggered.connect(self._confirm_cancel_recording)
            menu.addAction(cancel_action)
            if self.isSignalConnected(QMetaMethod.fromSignal(self.highlightRequested)):
                mark = menu.addAction(
                    style.standardIcon(QStyle.StandardPixmap.SP_DialogApplyButton),
                    "Destacar momento",
                )
                mark.triggered.connect(self.highlightRequested)
            if self.assistance_active is not None:
                active = self.assistance_active()
                toggle = menu.addAction(
                    icon("chat", desktop_theme().accent),
                    "Detener asistencia" if active else "Activar asistencia",
                )
                toggle.setObjectName("toggleAssistanceAction")

                def toggle_assistance() -> None:
                    if self._snapshot.state in {
                        ApplicationState.RECORDING,
                        ApplicationState.PAUSED,
                    }:
                        self.assistantToggleRequested.emit(not active)

                toggle.triggered.connect(toggle_assistance)
            if self.isSignalConnected(QMetaMethod.fromSignal(self.assistantRequested)):
                settings = menu.addAction(
                    icon("gear", desktop_theme().secondary),
                    "Ajustes de asistencia" if self.assistance_active is not None else "Asistencia",
                )
                settings.triggered.connect(self.assistantRequested)
        elif state in {ApplicationState.STOPPING, ApplicationState.PROCESSING}:
            cancel_action = QAction(
                style.standardIcon(QStyle.StandardPixmap.SP_DialogCancelButton),
                "Cancelar procesamiento",
                menu,
            )
            cancel_action.setObjectName("cancelProcessingAction")
            cancel_action.triggered.connect(self._confirm_cancel_processing)
            menu.addAction(cancel_action)
        return menu

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:  # noqa: N802
        menu = self.build_context_menu()
        if menu.actions():
            menu.exec(event.globalPos())
        menu.deleteLater()
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() is Qt.MouseButton.LeftButton:
            self._press_global = event.globalPosition().toPoint()
            self._window_at_press = self.pos()
            self._dragged = False
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if (
            self._press_global is not None
            and self._window_at_press is not None
            and event.buttons() & Qt.MouseButton.LeftButton
        ):
            delta = event.globalPosition().toPoint() - self._press_global
            if delta.manhattanLength() >= QApplication.startDragDistance():
                self._dragged = True
                self.move(self._window_at_press + delta)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() is Qt.MouseButton.LeftButton and self._press_global is not None:
            if not self._dragged:
                self.restoreRequested.emit()
            self._press_global = None
            self._window_at_press = None
            self._dragged = False
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, _event: object) -> None:  # noqa: N802
        state = self._snapshot.state
        if state is ApplicationState.IDLE:
            return
        with QPainter(self) as p:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            # Windows layered windows pass clicks through fully transparent pixels.
            # Keep the center draggable without a visible plate or opaque corners.
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(0, 0, 0, 1))
            p.drawEllipse(QPointF(self.width() / 2, self.height() / 2), 30, 30)
            p.setBrush(Qt.BrushStyle.NoBrush)
            if _is_active_overlay_state(state):
                frame = halo_frame(state, self._preferences.accent, self._phase, sqrt(self._level))
                draw_halo(p, QRectF(self.rect()), frame, self._preferences.transparency)
                if self.hasFocus():
                    p.setPen(QPen(self._preferences.accent, 1, Qt.PenStyle.DotLine))
                    p.setOpacity(0.55 * (1 - self._preferences.transparency / 100))
                    p.drawEllipse(QRectF(self.rect()).adjusted(2, 2, -2, -2))
                return

            color = {
                ApplicationState.COMPLETED: QColor("#21b36b"),
                ApplicationState.FAILED: QColor("#e5484d"),
                ApplicationState.CANCELLED: QColor("#abb0c4"),
            }[state]
            p.translate(self.width() / 2, self.height() / 2)
            p.setPen(QPen(color, 2.2))
            p.drawEllipse(QPointF(), 22, 22)
            p.setPen(QPen(color, 4.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            if state is ApplicationState.COMPLETED:
                p.drawLine(-10, 0, -4, 6)
                p.drawLine(-4, 6, 11, -8)
            elif state is ApplicationState.FAILED:
                p.drawLine(-7, -7, 7, 7)
                p.drawLine(-7, 7, 7, -7)
            else:
                p.drawLine(-9, 0, 9, 0)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        # Alt+F4 on a focused Halo must leave the user a way to stop recording.
        if _is_active_overlay_state(self._snapshot.state):
            event.ignore()
            self.restoreRequested.emit()
            return
        super().closeEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.restoreRequested.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    @Slot()
    def _animate(self) -> None:
        self._phase += self._animation_timer.interval() / 1000
        if self._snapshot.state is ApplicationState.RECORDING:
            # Let the rim settle even if the last sample before a gap was loud.
            if self._last_sample.isValid() and self._last_sample.elapsed() > 220:
                self._target_level = 0.0
            rate = 0.54 if self._target_level > self._level else 0.24
            self._level += (self._target_level - self._level) * rate
            if self._target_level == 0 and self._level < 0.0001:
                self._level = 0.0
                self._animation_timer.stop()
        self.update()

    @Slot()
    def _finish_terminal_display(self) -> None:
        self._animation_timer.stop()
        self.hide()
        self.terminalDisplayFinished.emit()

    @Slot()
    def _confirm_cancel_recording(self) -> None:
        confirm_cancellation(self, self._controller, processing=False)

    @Slot()
    def _confirm_cancel_processing(self) -> None:
        confirm_cancellation(self, self._controller, processing=True)


def _is_active_overlay_state(state: ApplicationState) -> bool:
    return state in {
        ApplicationState.PREPARING,
        ApplicationState.RECORDING,
        ApplicationState.PAUSED,
        ApplicationState.STOPPING,
        ApplicationState.PROCESSING,
    }
