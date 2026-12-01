"""Deliberately small Qt Widgets shell for the Windows application."""

from __future__ import annotations

from collections.abc import Callable

from here.intelligence.store import ProductCancellation
from here.memory.models import Citation
from here.ui.about import AboutDialog
from here.ui.bridge import BackgroundJobs
from here.ui.contract import (
    ApplicationSnapshot,
    ApplicationState,
    ApplicationUiAdapter,
    VisualController,
)
from here.ui.intelligence import ExtractionView, IntelligenceView
from here.ui.library import LibraryView
from here.ui.preferences import VisualPreferences
from PySide6.QtCore import Qt, Signal, Slot
from PySide6.QtGui import QCloseEvent, QColor, QPalette
from PySide6.QtWidgets import (
    QColorDialog,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSystemTrayIcon,
    QTabBar,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

STATE_LABELS = {
    ApplicationState.IDLE: "Listo para grabar",
    ApplicationState.PREPARING: "Preparando dispositivos…",
    ApplicationState.RECORDING: "Grabando micrófono y audio del sistema",
    ApplicationState.PAUSED: "Grabación pausada",
    ApplicationState.STOPPING: "Finalizando captura…",
    ApplicationState.PROCESSING: "Procesando sesión…",
    ApplicationState.COMPLETED: "Sesión completada",
    ApplicationState.FAILED: "La sesión terminó con un error",
    ApplicationState.CANCELLED: "Operación cancelada",
}


def _display_error(error: object) -> str:
    return str(error) or type(error).__name__


class MainWindow(QMainWindow):
    """Minimal controls backed exclusively by the shared application contract."""

    idleCloseRequested = Signal()
    exitRequested = Signal()
    diagnosticsRequested = Signal(str)
    recoveryRequested = Signal(object)

    def __init__(
        self,
        controller: VisualController,
        preferences: VisualPreferences,
        jobs: BackgroundJobs | None = None,
    ) -> None:
        super().__init__()
        self._controller = controller
        self._preferences = preferences
        self._snapshot = controller.snapshot
        self._background_busy = False
        self._close_to_tray = False
        self._exiting = False
        self._jobs = jobs if jobs is not None else BackgroundJobs()
        self._questions: IntelligenceView | None = None
        self._extraction: ExtractionView | None = None
        self._delete_jobs: set[int] = set()
        self._jobs.settled.connect(self._deletion_settled)

        self.setWindowTitle("here")
        self.setMinimumWidth(430)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)

        self._state_label = QLabel()
        self._state_label.setObjectName("stateLabel")
        self._state_label.setStyleSheet("font-size: 18px; font-weight: 600")

        self._detail_label = QLabel()
        self._detail_label.setObjectName("detailLabel")
        self._detail_label.setWordWrap(True)

        self._source_label = QLabel(f"Fuentes: {controller.source_label}")
        self._source_label.setObjectName("sourceLabel")
        self._destination_label = QLabel(f"Destino: {controller.output_dir}")
        self._destination_label.setObjectName("destinationLabel")
        self._destination_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )

        self._level = QProgressBar()
        self._level.setObjectName("combinedAudioLevel")
        self._level.setRange(0, 100)
        self._level.setTextVisible(False)
        self._level.setAccessibleName("Nivel de audio combinado")

        self._start_button = QPushButton("Iniciar grabación")
        self._start_button.setObjectName("startButton")
        self._start_button.clicked.connect(lambda: self._invoke(self._controller.start_recording))

        self._pause_button = QPushButton("Pausar")
        self._pause_button.setObjectName("pauseButton")
        self._pause_button.clicked.connect(self._toggle_pause)

        self._stop_button = QPushButton("Detener y guardar")
        self._stop_button.setObjectName("stopButton")
        self._stop_button.clicked.connect(self._controller.stop_and_process)

        self._cancel_button = QPushButton("Cancelar")
        self._cancel_button.setObjectName("cancelButton")
        self._cancel_button.clicked.connect(self._confirm_cancel)

        self._retry_button = QPushButton("Reintentar procesamiento")
        self._retry_button.setObjectName("retryButton")
        self._retry_button.clicked.connect(lambda: self._invoke(self._controller.retry_processing))

        self._exit_button = QPushButton("Salir")
        self._exit_button.setObjectName("exitButton")
        self._exit_button.clicked.connect(self.exitRequested)
        self._diagnostics_label = QLabel()
        self._diagnostics_label.setObjectName("diagnosticsLabel")
        self._diagnostics_label.setWordWrap(True)
        self._diagnostic_buttons = []
        diagnostic_actions = QHBoxLayout()
        for text, name, source in [
            ("Ver dispositivos", "devicesButton", "devices"),
            ("Probar micrófono", "testMicrophoneButton", "microphone"),
            ("Probar sistema", "testSystemButton", "system audio"),
        ]:
            button = QPushButton(text)
            button.setObjectName(name)
            button.clicked.connect(
                lambda checked=False, source=source: self.diagnosticsRequested.emit(source)
            )
            self._diagnostic_buttons.append(button)
            diagnostic_actions.addWidget(button)
        self._recovery_selector = QComboBox()
        self._recovery_selector.setObjectName("recoverySelector")
        self._recover_button = QPushButton("Recuperar y reintentar")
        self._recover_button.setObjectName("recoverButton")
        self._recover_button.clicked.connect(
            lambda: self.recoveryRequested.emit(self._recovery_selector.currentData())
        )
        self._recovery_selector.currentIndexChanged.connect(lambda: self._update_enabled())
        self._recovery_label = QLabel()
        self._recovery_label.setObjectName("recoveryLabel")
        self._recovery_label.setWordWrap(True)

        self._color_button = QPushButton("Color del indicador")
        self._color_button.setObjectName("accentButton")
        self._color_button.clicked.connect(self._choose_accent)

        actions = QHBoxLayout()
        actions.addWidget(self._start_button)
        actions.addWidget(self._pause_button)
        actions.addWidget(self._stop_button)
        actions.addWidget(self._cancel_button)
        actions.addWidget(self._retry_button)

        layout = QVBoxLayout()
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(14)
        layout.addWidget(self._state_label)
        layout.addWidget(self._detail_label)
        layout.addWidget(self._source_label)
        layout.addWidget(self._destination_label)
        layout.addWidget(self._level)
        layout.addLayout(diagnostic_actions)
        layout.addWidget(self._diagnostics_label)
        layout.addWidget(self._recovery_label)
        layout.addWidget(self._recovery_selector)
        layout.addWidget(self._recover_button)
        layout.addLayout(actions)
        layout.addWidget(self._color_button, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(self._exit_button, alignment=Qt.AlignmentFlag.AlignRight)

        central = QWidget()
        central.setLayout(layout)
        self.tabs = QTabWidget()
        self.tabs.setAccessibleName("Captura y biblioteca")
        self.tabs.addTab(central, "Captura")
        self.library = LibraryView(
            controller,
            self._jobs,
            intelligence_available=(
                isinstance(controller, ApplicationUiAdapter) and controller.intelligence_available
            ),
        )
        self.library.recording_requested.connect(self.start_new_recording)
        self.library.ask_requested.connect(self._open_questions)
        self.library.extraction_requested.connect(self._open_extraction)
        self.tabs.addTab(self.library, "Biblioteca")
        self.setCentralWidget(self.tabs)
        about_action = self.menuBar().addAction("Acerca de")
        about_action.triggered.connect(self._open_about)
        for label in central.findChildren(QLabel):
            label.setTextFormat(Qt.TextFormat.PlainText)

        self._preferences.accentChanged.connect(self._update_accent_button)
        self._update_accent_button(self._preferences.accent)
        self.set_snapshot(self._snapshot)

    @Slot()
    def _open_about(self) -> None:
        AboutDialog(self).open()

    def _open_questions(self, meeting_ids: tuple[str, ...]) -> None:
        if self._delete_jobs or not isinstance(self._controller, ApplicationUiAdapter):
            return
        if self._questions is None:
            self._questions = IntelligenceView(
                self._controller,
                self._jobs,
                self._open_citation,
                meeting_ids=meeting_ids,
                preferences=self._preferences,
                cancellation_factory=ProductCancellation,
            )
            self._add_intelligence_tab(self._questions, "Preguntar")
        else:
            self._questions.set_meetings(meeting_ids)
            self.tabs.setCurrentWidget(self._questions)

    def _open_extraction(self, meeting_id: str) -> None:
        if self._delete_jobs or not isinstance(self._controller, ApplicationUiAdapter):
            return
        if self._extraction is not None:
            self._close_intelligence_tab(self._extraction)
        self._extraction = ExtractionView(
            self._controller,
            self._jobs,
            self._open_citation,
            meeting_id=meeting_id,
            preferences=self._preferences,
            cancellation_factory=ProductCancellation,
        )
        self._add_intelligence_tab(self._extraction, "Extraer")

    def _add_intelligence_tab(self, view: IntelligenceView | ExtractionView, title: str) -> None:
        index = self.tabs.addTab(view, title)
        close = QToolButton(self.tabs)
        close.setText("×")
        close.setAccessibleName(f"Cerrar {title}")
        close.clicked.connect(lambda: self._close_intelligence_tab(view))
        self.tabs.tabBar().setTabButton(index, QTabBar.ButtonPosition.RightSide, close)
        self.tabs.setCurrentIndex(index)

    def _close_intelligence_tab(self, view: IntelligenceView | ExtractionView) -> None:
        view.close()
        self.tabs.removeTab(self.tabs.indexOf(view))
        if view is self._questions:
            self._questions = None
        if view is self._extraction:
            self._extraction = None
        view.deleteLater()

    def _open_citation(self, citation: Citation) -> None:
        if not self._delete_jobs:
            self.tabs.setCurrentWidget(self.library)
            self.library.open_target(citation)

    def refresh_intelligence(self) -> None:
        if not self._delete_jobs:
            for view in (self._questions, self._extraction):
                if view is not None:
                    view.catalog_changed()

    def pause_for_delete(self, request_id: int, meeting_id: str) -> None:
        self.library._pause_for_delete(request_id, meeting_id)
        self._delete_jobs.add(request_id)
        for view in (self._questions, self._extraction):
            if view is not None:
                view.setEnabled(False)
                view.pause_for_delete(meeting_id)

    @Slot(int)
    def _deletion_settled(self, request_id: int) -> None:
        if request_id not in self._delete_jobs:
            return
        self._delete_jobs.remove(request_id)
        if not self._delete_jobs:
            for view in (self._questions, self._extraction):
                if view is not None:
                    view.setEnabled(True)

    def shutdown_intelligence(self) -> None:
        for view in (self._questions, self._extraction):
            if view is not None:
                self._close_intelligence_tab(view)

    @property
    def snapshot(self) -> ApplicationSnapshot:
        return self._snapshot

    @Slot(object)
    def set_snapshot(self, snapshot: ApplicationSnapshot) -> None:
        self._snapshot = snapshot
        state = snapshot.state
        self.library.set_application_state(state)
        source_text = (
            " · ".join(f"{item.label}: {item.device_name}" for item in snapshot.opened_sources)
            or self._controller.source_label
        )
        self._source_label.setText(f"Fuentes: {source_text}")
        self._state_label.setText(STATE_LABELS[state])

        detail = ""
        if snapshot.last_error is not None:
            detail = snapshot.last_error.message
        elif snapshot.memory_warning:
            detail = snapshot.memory_warning
        elif snapshot.recoverable and state in {
            ApplicationState.FAILED,
            ApplicationState.CANCELLED,
        }:
            detail = "El audio está guardado y la sesión se puede reintentar."
        self._detail_label.setText(detail)
        self._detail_label.setVisible(bool(detail))

        recording = state in {ApplicationState.RECORDING, ApplicationState.PAUSED}
        self._start_button.setVisible(
            state
            in {
                ApplicationState.IDLE,
                ApplicationState.COMPLETED,
                ApplicationState.FAILED,
                ApplicationState.CANCELLED,
            }
        )
        self._start_button.setText(
            "Iniciar grabación" if state is ApplicationState.IDLE else "Nueva grabación"
        )
        self._pause_button.setVisible(recording)
        self._pause_button.setText("Reanudar" if state is ApplicationState.PAUSED else "Pausar")
        self._stop_button.setVisible(recording)
        self._cancel_button.setVisible(
            state
            in {
                ApplicationState.PREPARING,
                ApplicationState.RECORDING,
                ApplicationState.PAUSED,
                ApplicationState.STOPPING,
                ApplicationState.PROCESSING,
            }
        )
        self._retry_button.setVisible(
            snapshot.recoverable and state in {ApplicationState.FAILED, ApplicationState.CANCELLED}
        )
        self._level.setVisible(state is ApplicationState.RECORDING)
        if state is not ApplicationState.RECORDING:
            self._level.setValue(0)
        self._update_enabled()

    def _invoke(self, operation, *, on_error: Callable[[], None] | None = None):
        try:
            operation()
        except Exception as exc:
            self._detail_label.setText(str(exc))
            self._detail_label.show()
            if on_error is not None:
                on_error()

    def start_new_recording(self, *, on_error: Callable[[], None] | None = None) -> None:
        snapshot = self._controller.snapshot
        if (
            snapshot.has_active_work
            or not snapshot.worker_complete
            or self._background_busy
            or self._exiting
        ):
            return
        self.tabs.setCurrentIndex(0)
        self._invoke(self._controller.start_recording, on_error=on_error)

    def set_background_busy(self, busy, *, exiting=False):
        self._background_busy = busy
        self._exiting = exiting
        self._update_enabled()

    def _update_enabled(self):
        idle = (
            not self._snapshot.has_active_work
            and self._snapshot.worker_complete
            and not self._background_busy
            and not self._exiting
        )
        for button in [self._start_button, self._retry_button, *self._diagnostic_buttons]:
            button.setEnabled(idle)
        self._recovery_selector.setEnabled(idle)
        candidate = self._recovery_selector.currentData()
        self._recover_button.setEnabled(idle and candidate is not None and candidate.can_retry)
        if self._exiting:
            self._cancel_button.setEnabled(False)
            self._pause_button.setEnabled(False)
            self._detail_label.setText("Guardando y cerrando…")
            self._detail_label.show()

    def set_diagnostics(self, value, error=None):
        if error is not None:
            text = f"Error de audio: {_display_error(error)}"
        elif isinstance(value, tuple):
            text = " · ".join(f"{item.source}: {item.name}" for item in value)
        else:
            signal = "Señal detectada" if value.has_signal else "Sin señal"
            text = f"{value.device.name}: {signal} ({value.duration_seconds:g} s)"
        self._diagnostics_label.setText(text)

    def set_recovery_error(self, error):
        """A failed explicit retry leaves the current selection available to try again."""
        self._recovery_label.setText(_display_error(error))

    def set_recovery(self, candidates, error=None):
        self._recovery_selector.clear()
        for item in candidates or []:
            text = f"{item.display_id} · {item.status} · {item.recorded_duration_seconds:.1f} s"
            if item.error_summary:
                text += f" · {item.error_summary}"
            self._recovery_selector.addItem(text, item)
        self._recovery_label.setText(
            _display_error(error)
            if error is not None
            else (
                "Sesiones recuperables"
                if candidates
                else "No hay sesiones pendientes de recuperación."
            )
        )
        self._update_enabled()

    @Slot(float)
    def set_audio_level(self, level: float) -> None:
        if self._snapshot.state is ApplicationState.RECORDING:
            self._level.setValue(round(min(1.0, max(0.0, level)) * 100))

    @Slot()
    def _toggle_pause(self) -> None:
        if self._snapshot.state is ApplicationState.PAUSED:
            self._controller.resume_recording()
        elif self._snapshot.state is ApplicationState.RECORDING:
            self._controller.pause_recording()

    @Slot()
    def _confirm_cancel(self) -> None:
        if self._snapshot.state in {
            ApplicationState.STOPPING,
            ApplicationState.PROCESSING,
        }:
            answer = QMessageBox.question(
                self,
                "Cancelar procesamiento",
                "Se detendrá el procesamiento. El audio y la sesión recuperable se conservarán.",
                QMessageBox.StandardButton.Cancel | QMessageBox.StandardButton.Yes,
                QMessageBox.StandardButton.Cancel,
            )
            if answer is QMessageBox.StandardButton.Yes:
                self._controller.cancel_processing()
            return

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
    def _choose_accent(self) -> None:
        selected = QColorDialog.getColor(
            self._preferences.accent,
            self,
            "Color del indicador",
        )
        if selected.isValid():
            self._preferences.set_accent(selected)

    @Slot(QColor)
    def _update_accent_button(self, color: QColor) -> None:
        palette = self._color_button.palette()
        palette.setColor(QPalette.ColorRole.Button, color)
        palette.setColor(
            QPalette.ColorRole.ButtonText,
            Qt.GlobalColor.white if color.lightnessF() < 0.55 else Qt.GlobalColor.black,
        )
        self._color_button.setPalette(palette)
        self._color_button.setAutoFillBackground(True)

    def set_close_to_tray(self, enabled: bool) -> None:
        self._close_to_tray = enabled

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 (Qt override)
        if self._close_to_tray and QSystemTrayIcon.isSystemTrayAvailable():
            event.ignore()
            self.hide()
            return
        self.shutdown_intelligence()
        if self._controller.snapshot.has_active_work:
            event.ignore()
            self.hide()
            return
        event.accept()
        self.idleCloseRequested.emit()
