"""Transparent, frameless live-logo overlay."""

from __future__ import annotations

from here.ui.capture import BUSY_STATES
from here.ui.contract import ApplicationSnapshot, ApplicationState, VisualController
from here.ui.identity import draw_mark
from here.ui.preferences import VisualPreferences
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, QTimer, Signal, Slot
from PySide6.QtGui import (
    QAction,
    QColor,
    QContextMenuEvent,
    QFont,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPen,
)
from PySide6.QtWidgets import QApplication, QMenu, QMessageBox, QStyle, QWidget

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
    terminalDisplayFinished = Signal()

    def __init__(
        self,
        controller: VisualController,
        preferences: VisualPreferences,
    ) -> None:
        super().__init__(None)
        self._controller = controller
        self._preferences = preferences
        self._snapshot = ApplicationSnapshot()
        self._level = 0.0
        self._target_level = 0.0
        self._phase = 0.0
        self._press_global: QPoint | None = None
        self._window_at_press: QPoint | None = None
        self._dragged = False

        self.setObjectName("liveLogoOverlay")
        self.setFixedSize(166, 54)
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

        self._preferences.accentChanged.connect(lambda _color: self.update())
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
            else:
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
        self.update()

    @Slot(float)
    def set_audio_level(self, level: float) -> None:
        if self._snapshot.state is ApplicationState.RECORDING:
            self._target_level = min(1.0, max(0.0, level))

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

            cancel_action = QAction(
                style.standardIcon(QStyle.StandardPixmap.SP_TrashIcon),
                "Cancelar grabación",
                menu,
            )
            cancel_action.setObjectName("cancelRecordingAction")
            cancel_action.triggered.connect(self._confirm_cancel_recording)
            menu.addAction(cancel_action)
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
            p.setPen(QPen(QColor("#bfb5ff"), 2) if self.hasFocus() else QPen(QColor("#555574"), 1))
            p.setBrush(QColor("#18192f"))
            p.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 22, 22)

            accent = self._preferences.accent
            # Retain the user's exact color, including very light and very dark accents.
            badge = QRectF(9, 9, 36, 36)
            p.setPen(Qt.PenStyle.NoPen)
            dark = accent.lightnessF() < 0.38 and self._snapshot.has_active_work
            p.setBrush(QColor("#f6f6ff") if dark else QColor("#2a294b"))
            p.drawEllipse(badge)
            p.save()
            p.translate(15, 15)
            self._draw_symbol(p, state, accent)
            p.restore()

            font = QFont("Segoe UI")
            font.setPixelSize(14)
            font.setWeight(QFont.Weight.DemiBold)
            p.setFont(font)
            p.setPen(QColor("#fcfbff"))
            p.drawText(
                QRectF(55, 0, self.width() - 65, self.height()),
                Qt.AlignmentFlag.AlignVCenter,
                _CAPTIONS[state],
            )
            if state is ApplicationState.RECORDING:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor("#ff526f"))
                p.drawEllipse(QPointF(self.width() - 21, 27), 4.5, 4.5)

    def _draw_symbol(self, p: QPainter, state: ApplicationState, accent: QColor) -> None:
        if state is ApplicationState.RECORDING:
            draw_mark(p, accent, self._level)
            return
        if state in BUSY_STATES:
            p.setPen(QPen(accent, 2.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            start = int(-self._phase * 360 * 16)
            p.drawArc(QRectF(1, 1, 22, 22), start, 240 * 16)
            p.translate(6, 6)
            p.scale(0.5, 0.5)
            draw_mark(p, accent)
            return
        color = {
            ApplicationState.PAUSED: accent,
            ApplicationState.COMPLETED: QColor("#21b36b"),
            ApplicationState.FAILED: QColor("#e5484d"),
            ApplicationState.CANCELLED: QColor("#abb0c4"),
        }[state]
        p.setPen(QPen(color, 3.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        if state is ApplicationState.PAUSED:
            for x in (8, 16):
                p.drawLine(QPointF(x, 5), QPointF(x, 19))
        elif state is ApplicationState.COMPLETED:
            p.drawLine(QPointF(3, 12), QPointF(9, 18))
            p.drawLine(QPointF(9, 18), QPointF(21, 6))
        elif state is ApplicationState.FAILED:
            p.drawLine(QPointF(5, 5), QPointF(19, 19))
            p.drawLine(QPointF(5, 19), QPointF(19, 5))
        else:
            p.drawLine(QPointF(5, 12), QPointF(19, 12))

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.restoreRequested.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    @Slot()
    def _animate(self) -> None:
        self._phase = (self._phase + 0.028) % 1.0
        self._level += (self._target_level - self._level) * 0.24
        self.update()

    @Slot()
    def _finish_terminal_display(self) -> None:
        self._animation_timer.stop()
        self.hide()
        self.terminalDisplayFinished.emit()

    @Slot()
    def _confirm_cancel_recording(self) -> None:
        answer = QMessageBox.question(
            self,
            "Cancelar grabación",
            "Se perderá el audio capturado y no se creará una sesión. ¿Continuar?",
            QMessageBox.StandardButton.Cancel | QMessageBox.StandardButton.Yes,
            QMessageBox.StandardButton.Cancel,
        )
        if answer is QMessageBox.StandardButton.Yes:
            self._controller.cancel_recording()

    @Slot()
    def _confirm_cancel_processing(self) -> None:
        answer = QMessageBox.question(
            self,
            "Cancelar procesamiento",
            "Se detendrá el procesamiento. El audio y la sesión recuperable se conservarán.",
            QMessageBox.StandardButton.Cancel | QMessageBox.StandardButton.Yes,
            QMessageBox.StandardButton.Cancel,
        )
        if answer is QMessageBox.StandardButton.Yes:
            self._controller.cancel_processing()


def _is_active_overlay_state(state: ApplicationState) -> bool:
    return state in {
        ApplicationState.PREPARING,
        ApplicationState.RECORDING,
        ApplicationState.PAUSED,
        ApplicationState.STOPPING,
        ApplicationState.PROCESSING,
    }
