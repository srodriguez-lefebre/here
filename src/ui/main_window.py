"""Desktop navigation and recording controls."""

from __future__ import annotations

from collections.abc import Callable
from html import escape

from here.config.paths import is_development
from here.intelligence.memory_changes import Change
from here.intelligence.store import ProductCancellation
from here.memory.models import Citation
from here.memory.project_memory import auto_title
from here.ui.about import AboutDialog
from here.ui.bridge import BackgroundJobs
from here.ui.capture import SOURCE_LABELS, CaptureMonitor, SourceChoice, confirm_cancellation
from here.ui.capture_options import LIVE_MODES, CaptureOptions
from here.ui.contract import (
    ApplicationSnapshot,
    ApplicationState,
    ApplicationUiAdapter,
    AudioDeviceInfo,
    SourceMode,
    VisualController,
)
from here.ui.identity import icon
from here.ui.indicator_dialog import IndicatorDialog
from here.ui.intelligence import ExtractionView, IntelligenceView
from here.ui.library import LibraryView
from here.ui.preferences import VisualPreferences
from here.ui.projects import ProjectBar, edit_project, populate
from here.ui.silence_alert import SilenceBanner, active_sources, device_choices
from here.ui.theme import ChoiceBox, desktop_theme, stylesheet
from PySide6.QtCore import QSignalBlocker, QSize, Qt, Signal, Slot
from PySide6.QtGui import QAction, QCloseEvent
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSystemTrayIcon,
    QTabBar,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

_DEVICE_NAME = Qt.ItemDataRole.UserRole + 1


def _device_row_index(box: ChoiceBox, name: str, preferred: int | None = None) -> int:
    matches = [i for i in range(1, box.count()) if box.itemData(i, _DEVICE_NAME) == name]
    if preferred is not None:
        for index in matches:
            if box.itemData(index) == preferred:
                return index
    return matches[0] if len(matches) == 1 else 0


def _display_error(error: object) -> str:
    return str(error) or type(error).__name__


class _HeaderEnd(QWidget):
    """Match the tab strip height when Qt places its two corner widgets."""

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(super().sizeHint().width(), 64)


class MainWindow(QMainWindow):
    """Controls backed exclusively by the shared application contract."""

    idleCloseRequested = Signal()
    exitRequested = Signal()
    compactRequested = Signal()
    assistantRequested = Signal()
    projectSelected = Signal(str)
    diagnosticsRequested = Signal(str)
    deviceSwitchRequested = Signal(str, object)
    devicesRefreshRequested = Signal()
    muteRequested = Signal(str)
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
        self._retry_invalidated = False
        self._background_busy = False
        self._close_to_tray = False
        self._exiting = False
        self._jobs = jobs if jobs is not None else BackgroundJobs()
        self._questions: IntelligenceView | None = None
        self._extraction: ExtractionView | None = None
        self._delete_jobs: set[int] = set()
        self._jobs.settled.connect(self._deletion_settled)

        self.setWindowTitle("Here Dev" if is_development() else "here")
        self.setWindowIcon(icon("here-dev" if is_development() else "here"))
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
        self._theme = desktop_theme()
        self.setStyleSheet(stylesheet(self._theme))
        self.resize(900, min(650, self.screen().availableGeometry().height() - 48))
        self.setMinimumSize(780 if is_development() else 650, 430)
        self.tabs = QTabWidget()
        self.tabs.setAccessibleName("Captura y biblioteca")
        self.tabs.setDocumentMode(False)
        self.tabs.setIconSize(QSize(18, 18))
        self._build_navigation()
        self._project: dict = {"id": "general", "name": "General"}
        self._capturing: dict = {}
        self.halo_contributions: Callable[[str], tuple[dict, ...]] | None = None
        self.memory_hints: Callable[[str], tuple[Change, ...]] | None = None
        self._live_text = ""
        self._projects = None
        self._project_error = ""
        if isinstance(controller, ApplicationUiAdapter):
            try:
                self._projects = controller.open_projects()
            except (OSError, ValueError, RuntimeError):
                self._project_error = "No se pudo abrir Proyectos. La captura sigue disponible."
        self._jobs.finished.connect(self._project_finished)
        central = self._capture_page()
        self.tabs.addTab(central, icon("wave", self._theme.accent), "Captura")
        self.library = LibraryView(
            controller,
            self._jobs,
            intelligence_available=(
                isinstance(controller, ApplicationUiAdapter) and controller.intelligence_available
            ),
        )
        self.library.recording_requested.connect(self.start_new_recording)
        self.library.recovery.requested.connect(self.recoveryRequested)
        self.library.ask_requested.connect(self._open_questions)
        self.library.extraction_requested.connect(self._open_extraction)
        self.tabs.addTab(self.library, icon("library", self._theme.secondary), "Biblioteca")
        self.setCentralWidget(self.tabs)
        self.library.projectChanged.connect(self._switch_project)
        self.library.assistantContextRevoked.connect(self.shutdown_intelligence)
        if self._projects:
            self._invoke(lambda: self._load_project("general"))
        if self._project_error:
            self._diagnostics_label.setText(self._project_error)
            self._diagnostics_label.show()
        for label in central.findChildren(QLabel):
            label.setTextFormat(Qt.TextFormat.PlainText)

        self._preferences.indicatorChanged.connect(self._update_accent_button)
        self._update_accent_button()
        self.set_snapshot(self._snapshot)

    @Slot()
    def _open_about(self) -> None:
        AboutDialog(self).open()

    def _build_navigation(self) -> None:
        brand = _HeaderEnd()
        name = QHBoxLayout(brand)
        name.setContentsMargins(30, 0, 32, 4)
        name.setSpacing(9)
        mark = QLabel()
        mark.setPixmap(self.windowIcon().pixmap(34, 34))
        name.addWidget(mark)
        wordmark = QLabel("here dev" if is_development() else "here")
        wordmark.setObjectName("wordmark")
        name.addWidget(wordmark)
        self.tabs.setCornerWidget(brand, Qt.Corner.TopLeftCorner)

        tools = _HeaderEnd()
        row = QHBoxLayout(tools)
        row.setContentsMargins(4, 0, 22, 0)
        row.setSpacing(4)
        self.dev_logs = None
        if is_development():
            from here.ui.dev_logs import HaloLogDialog

            self.dev_logs = HaloLogDialog(self)
            logs = QPushButton("Logs")
            logs.setObjectName("devLogs")
            logs.setToolTip("Ver diagnóstico de Halo")
            logs.clicked.connect(self.dev_logs.show)
            row.addWidget(logs)
        about = QToolButton()
        about.setObjectName("aboutButton")
        about.setAccessibleName("Acerca de Here")
        action = QAction(icon("info", self._theme.secondary), "Acerca de", about)
        action.setToolTip("Acerca de Here y actualizaciones")
        action.triggered.connect(self._open_about)
        about.setDefaultAction(action)
        row.addWidget(about)
        self.settings_button = QToolButton()
        self.settings_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.settings_button.hide()
        row.addWidget(self.settings_button)
        self._exit_button = self._button("Salir", "exitButton", "exit")
        self._exit_button.setToolTip("Salir de Here")
        self._exit_button.clicked.connect(self.exitRequested)
        row.addWidget(self._exit_button)
        self.tabs.setCornerWidget(tools, Qt.Corner.TopRightCorner)

    def add_settings_action(self, callback: Callable[[], None]) -> None:
        # Keep the desktop action available via the window's menu API and shortcuts.
        bar = self.menuBar()
        bar.hide()
        action = bar.addAction(icon("controls", self._theme.secondary), "Ajustes")
        action.triggered.connect(callback)
        self.settings_button.setDefaultAction(action)
        self.settings_button.show()

    def _button(self, text: str, name: str, glyph: str = "", role: str = "quiet") -> QPushButton:
        button = QPushButton(text)
        button.setObjectName(name)
        button.setProperty("role", role)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        if glyph:
            button.setIcon(icon(glyph, "#ffffff" if role == "primary" else self._theme.secondary))
            button.setIconSize(QSize(20, 20) if role == "primary" else QSize(17, 17))
        return button

    def _capture_page(self) -> QWidget:
        root = QWidget()
        stack = QVBoxLayout(root)
        stack.setContentsMargins(0, 0, 0, 0)
        stack.setSpacing(0)
        scroll = QScrollArea()
        stack.addWidget(scroll, 1)
        scroll.setWidgetResizable(True)
        scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        page = QWidget()
        page.setObjectName("capturePage")
        scroll.setWidget(page)
        wrap = QHBoxLayout(page)
        wrap.setContentsMargins(30, 22, 30, 12)
        content = QWidget()
        content.setMaximumWidth(1060)
        wrap.addWidget(content)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        self.project_bar = ProjectBar(self)
        self.project_bar.setVisible(self._projects is not None)
        self.project_bar.selector.currentIndexChanged.connect(
            lambda: self._switch_project(self.project_bar.selector.currentData())
        )
        self.project_bar.new.clicked.connect(lambda: self._edit_project(None))
        self.project_bar.edit.clicked.connect(lambda: self._edit_project(self._project["id"]))
        layout.addWidget(self.project_bar)
        self._monitor = CaptureMonitor()
        layout.addWidget(self._monitor, 4)
        self.capture = CaptureOptions(
            output_dir=getattr(self._controller, "output_dir", None), jobs=self._jobs
        )
        layout.addWidget(self.capture)
        self.capture.changed.connect(self._save_options)
        self.capture.assistantRequested.connect(self.assistantRequested)
        self.capture.startRequested.connect(self.start_new_recording)
        self.capture.stopRequested.connect(self._controller.stop_and_process)
        self.capture.pauseRequested.connect(self._toggle_pause)
        self._detail_label = QLabel()
        self._detail_label.setObjectName("detailLabel")
        self._detail_label.setWordWrap(True)
        layout.addWidget(self._detail_label)
        layout.addSpacing(2)
        self._options = QWidget()
        layout.addWidget(self._options)
        options = QVBoxLayout(self._options)
        options.setContentsMargins(0, 0, 0, 0)
        options.setSpacing(12)
        header = QHBoxLayout()
        heading = QLabel("¿Qué querés grabar?")
        heading.setProperty("role", "heading")
        header.addWidget(heading)
        header.addStretch()
        self._diagnostic_buttons: list[QPushButton] = []
        checks = QHBoxLayout()
        checks.setSpacing(6)
        for text, name, source, glyph in (
            ("Ver dispositivos", "devicesButton", "devices", "controls"),
            ("Probar micrófono", "testMicrophoneButton", "microphone", "mic"),
            ("Probar sistema", "testSystemButton", "system audio", "monitor"),
        ):
            button = self._button(text, name, glyph)
            button.clicked.connect(lambda checked=False, source=source: self._diagnose(source))
            self._diagnostic_buttons.append(button)
            (header if source == "devices" else checks).addWidget(button)
        options.addLayout(header)

        cards = QHBoxLayout()
        cards.setSpacing(13)
        self._sources = QButtonGroup(self)
        for mode, name, glyph, title, hint in (
            (
                SourceMode.BOTH,
                "sourceBoth",
                "both",
                "Micrófono y sistema",
                "Tu voz y el audio de la PC",
            ),
            (
                SourceMode.MICROPHONE,
                "sourceMicrophone",
                "mic",
                "Solo micrófono",
                "Tu voz o el ambiente",
            ),
            (
                SourceMode.SYSTEM_AUDIO,
                "sourceSystem",
                "monitor",
                "Solo sistema",
                "El audio de la PC",
            ),
        ):
            choice = SourceChoice(self._theme, mode, name, glyph, title, hint)
            self._sources.addButton(choice)
            choice.setChecked(mode is SourceMode.BOTH)
            cards.addWidget(choice, 1)
        self._sources.buttonClicked.connect(self._show_sources)
        self._sources.buttonClicked.connect(self._save_options)
        options.addLayout(cards)
        self._device_names = {"microphone": "", "system audio": ""}
        self._device_labels: dict[ChoiceBox, QLabel] = {}
        self._selectors, self._refresh = self._device_row(options, live=False)
        checks.addStretch()
        self._color_button = self._button("Personalizar Halo", "accentButton")
        self._color_button.clicked.connect(self._choose_accent)
        checks.addWidget(self._color_button)
        options.addLayout(checks)
        self._live_panel = QFrame()
        self._live_panel.setProperty("role", "panel")
        details = QVBoxLayout(self._live_panel)
        details.setContentsMargins(22, 18, 22, 20)
        details.setSpacing(8)
        live_header = QHBoxLayout()
        live_title = QLabel("Indicador flotante")
        live_title.setProperty("role", "heading")
        live_header.addWidget(live_title)
        live_header.addStretch()
        self._live_color = self._button("Personalizar Halo", "liveAccent")
        self._live_color.clicked.connect(self._choose_accent)
        live_header.addWidget(self._live_color)
        compact = self._button("Solo indicador", "compactButton", "wave", "normal")
        compact.setAccessibleDescription("Ocultar la ventana y continuar en segundo plano")
        compact.clicked.connect(self._compact)
        live_header.addWidget(compact)
        details.addLayout(live_header)
        self._live_selectors, self._live_refresh = self._device_row(details, live=True)
        self._silence_banner = SilenceBanner()
        self._silence_banner.switchRequested.connect(self.deviceSwitchRequested)
        self._silence_banner.muteRequested.connect(self.muteRequested)
        self._silence_banner.devicesRefreshRequested.connect(self.devicesRefreshRequested)
        details.addWidget(self._silence_banner)
        self._live_help = QLabel()
        self._live_help.setWordWrap(True)
        details.addWidget(self._live_help)
        self._confirmed = QLabel()
        self._confirmed.setTextFormat(Qt.TextFormat.PlainText)
        self._confirmed.setWordWrap(True)
        self._confirmed.hide()
        details.addWidget(self._confirmed)
        self._devices = QLabel()
        self._devices.setWordWrap(True)
        self._devices.setProperty("role", "note")
        self._devices.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        details.addWidget(self._devices)
        layout.addWidget(self._live_panel)
        self._diagnostics_label = QLabel()
        self._diagnostics_label.setObjectName("diagnosticsLabel")
        self._diagnostics_label.setWordWrap(True)
        self._diagnostics_label.hide()
        layout.addWidget(self._diagnostics_label)

        layout.addStretch()
        bottom = QWidget()
        bottom.setMaximumWidth(1120)
        bottom.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        bottom_layout = QVBoxLayout(bottom)
        bottom_layout.setContentsMargins(30, 0, 30, 22)
        bottom_layout.setSpacing(18)
        bottom_row = QHBoxLayout()
        bottom_row.addWidget(bottom)
        stack.addLayout(bottom_row)
        line = QFrame()
        line.setProperty("role", "rule")
        line.setFixedHeight(1)
        bottom_layout.addWidget(line)
        footer = QHBoxLayout()
        footer.setSpacing(12)
        destination = QVBoxLayout()
        destination.setSpacing(4)
        path = QHBoxLayout()
        folder = QLabel()
        folder.setPixmap(icon("folder", self._theme.secondary).pixmap(17, 17))
        path.addWidget(folder)
        self._destination_label = QLabel(str(self._controller.output_dir))
        self._destination_label.setObjectName("destinationLabel")
        self._destination_label.setAccessibleName("Destino de la grabación")
        self._destination_label.setToolTip(str(self._controller.output_dir))
        self._destination_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self._destination_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self._destination_label.setWordWrap(True)
        path.addWidget(self._destination_label, 1)
        destination.addLayout(path)
        self._notice = QLabel("Al grabar, se envía audio a OpenAI para transcribirlo.")
        self._notice.setProperty("role", "note")
        self._notice.setWordWrap(True)
        self._notice.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._notice.setText(self.capture.notice())
        destination.addWidget(self._notice)
        footer.addLayout(destination, 1)
        self._cancel_button = self._button("Cancelar", "cancelButton", role="danger")
        self._cancel_button.clicked.connect(self._confirm_cancel)
        self._pause_button = self._button("Pausar", "pauseButton", "pause", "normal")
        self._pause_button.clicked.connect(self._toggle_pause)
        self._stop_button = self._button("Detener y guardar", "stopButton", "stop", "primary")
        self._stop_button.clicked.connect(self._controller.stop_and_process)
        self._retry_button = self._button("Reintentar procesamiento", "retryButton", role="normal")
        self._retry_button.clicked.connect(lambda: self._invoke(self._controller.retry_processing))
        self._start_button = self._button("Iniciar", "startButton", "record", "primary")
        self._start_button.setAccessibleDescription("Iniciar grabación con la fuente elegida")
        self._start_button.clicked.connect(self.start_new_recording)
        for button in (
            self._cancel_button,
            self._pause_button,
            self._stop_button,
            self._retry_button,
            self._start_button,
        ):
            footer.addWidget(button)
        bottom_layout.addLayout(footer)
        QWidget.setTabOrder(self._sources.buttons()[-1], self._start_button)
        return root

    def _device_row(
        self, layout: QVBoxLayout, *, live: bool
    ) -> tuple[dict[str, ChoiceBox], QPushButton]:
        row = QHBoxLayout()
        boxes = {}
        for source, label, name in (
            ("microphone", "Micrófono", "liveMicSelector" if live else "micDeviceSelector"),
            ("system audio", "Sistema", "liveSystemSelector" if live else "systemDeviceSelector"),
        ):
            box = ChoiceBox()
            box.setObjectName(name)
            box.setAccessibleName(label)
            box.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            box.addItem("Predeterminado del sistema", None)
            caption = QLabel(label)
            caption.setBuddy(box)
            self._device_labels[box] = caption
            row.addWidget(caption)
            row.addWidget(box, 1)
            boxes[source] = box
            box.activated.connect(lambda _, key=source: self._device_changed(key, live))
            if not live:
                # Preference changes can also come from restoring capture options.
                box.currentIndexChanged.connect(
                    lambda _, key=source: self._device_changed(key, False)
                )
        refresh = self._button(
            "Actualizar", "liveRefreshDevicesButton" if live else "refreshDevicesButton"
        )
        refresh.clicked.connect(self.devicesRefreshRequested)
        row.addWidget(refresh)
        layout.addLayout(row)
        return boxes, refresh

    def _device_changed(self, source: str, live: bool) -> None:
        if live:
            self.deviceSwitchRequested.emit(source, self._live_selectors[source].currentData())
        else:
            box = self._selectors[source]
            name = box.currentData(_DEVICE_NAME) or ""
            if self._device_names[source] != name:
                self._device_names[source] = name
                self._save_options()

    def set_available_devices(self, devices: tuple[AudioDeviceInfo, ...]) -> None:
        self._silence_banner.set_available_devices(devices)
        selected = {source: box.currentData() for source, box in self._selectors.items()}
        for selectors in (self._selectors, self._live_selectors):
            for source, box in selectors.items():
                with QSignalBlocker(box):
                    box.clear()
                    box.addItem("Predeterminado del sistema", None)
                    for item, label in device_choices(devices, source):
                        box.addItem(label, item.index)
                        box.setItemData(box.count() - 1, item.name, _DEVICE_NAME)
                        if getattr(item, "is_default", False):
                            box.setItemData(0, item.name, Qt.ItemDataRole.ToolTipRole)
        self._restore_devices(selected)
        self.sync_live_devices()

    def _restore_devices(self, selected: dict[str, int | None] | None = None) -> None:
        for source, box in self._selectors.items():
            with QSignalBlocker(box):
                preferred = selected.get(source) if selected else None
                box.setCurrentIndex(_device_row_index(box, self._device_names[source], preferred))

    def selected_device_id(self, source: str) -> int | None:
        box = self._selectors.get(source)
        return box.currentData() if box else None

    def sync_live_devices(self) -> None:
        opened = self._snapshot.opened_sources
        self._silence_banner.set_opened_sources(opened)
        live = self._snapshot.state in {ApplicationState.RECORDING, ApplicationState.PAUSED}
        self._live_refresh.setVisible(live)
        active = active_sources(self._snapshot, self._mode)
        for source, box in self._live_selectors.items():
            self._show_selector(box, live and source in active)
            device = next((item for item in opened if item.label == source), None)
            with QSignalBlocker(box):
                index = (
                    _device_row_index(box, device.device_name, device.device_index) if device else 0
                )
                box.setCurrentIndex(index)

    def _show_selector(self, box: ChoiceBox, visible: bool) -> None:
        box.setVisible(visible)
        self._device_labels[box].setVisible(visible)

    def set_silence_alerts(self, alerts) -> None:
        self._silence_banner.set_alerts(alerts)

    def _edit_project(self, identity):
        def edit():
            if project := edit_project(self, self._projects, identity):
                self._load_project(project)

        self._invoke(edit)

    def _switch_project(self, identity):
        if identity and identity != self._project["id"] and not self._snapshot.has_active_work:

            def restore():
                for box in (self.project_bar.selector, self.library.project_selector):
                    with QSignalBlocker(box):
                        box.setCurrentIndex(box.findData(self._project["id"]))
                self.library._project_notice("No se pudo cambiar de proyecto.")

            self._invoke(lambda: self._load_project(identity), on_error=restore)

    def reset_library(self):
        self.clear_capture()
        if self._projects is not None:
            self._project = {"id": "general", "name": "General"}
            self._invoke(lambda: self._load_project("general"))
        self.library.invalidate_catalog()

    def _load_project(self, identity):
        assert self._projects is not None
        if identity != self._project["id"]:
            self._projects.configure(identity)
        rows = self._projects.projects()
        target = next(row for row in rows if row["id"] == identity)
        if target.get("source") not in {mode.value for mode in SourceMode}:
            target["source"] = "both"
        self._project = target
        populate(self.project_bar.selector, rows, identity)
        saved = self._project.get("capture", {})
        self.capture.load(saved)
        self._device_names = {
            "microphone": saved.get("microphone_device_name", ""),
            "system audio": saved.get("system_device_name", ""),
        }
        self._restore_devices()
        self._notice.setText(self.capture.notice())
        for button in self._sources.buttons():
            assert isinstance(button, SourceChoice)
            button.setChecked(button.mode.value == self._project.get("source", "both"))
        self._show_sources()
        self.shutdown_intelligence()
        if isinstance(self._controller, ApplicationUiAdapter):
            self._controller.project_scope = identity if len(rows) > 1 else None
        self.library.select_project(rows, identity)
        self.projectSelected.emit(identity)

    @property
    def current_project_id(self) -> str:
        return str(self._project["id"])

    def _save_options(self):
        self._notice.setText(self.capture.notice())
        if self._projects:
            self._invoke(
                lambda: self._projects.configure(
                    self._project["id"],
                    capture=dict(
                        self.capture.options(),
                        microphone_device_name=self._device_names["microphone"],
                        system_device_name=self._device_names["system audio"],
                    ),
                    source=self._mode.value,
                )
            )

    def capture_options(self) -> dict:
        data = self.capture.options()
        project = self._project
        remaining = None
        if self._projects and data["mode"] not in ("audio_only", "local"):
            rate, used, limit = self._projects.budget(project["id"])
            if limit and rate:
                remaining = max(0, int((limit - used) * 60 / rate))
        return dict(
            data,
            microphone_device_id=self.selected_device_id("microphone"),
            system_device_id=self.selected_device_id("system audio"),
            project_id=project["id"],
            glossary=project.get("glossary", ""),
            remaining_seconds=remaining,
            goal=project.get("goal", "Trabajo"),
        )

    def start_options(self) -> dict:
        return self._capturing or self.capture_options()

    def project_meeting_ids(self) -> tuple[str, ...]:
        return self._projects.ids(self._project["id"]) if self._projects else ()

    @Slot()
    def mark_moment(self):
        self.capture.mark()

    @Slot(str)
    def accept_live_text(self, text: str):
        self._live_text = text
        title = auto_title(text)
        tail = text[-320:]
        prefix = title + "\n" if title and not tail.startswith(title) else ""
        self._confirmed.setText(prefix + tail)
        self._confirmed.setVisible(bool(text.strip()))

    @Slot(str, bool)
    def show_transcript(self, text: str, final: bool) -> None:
        if final:
            self.accept_live_text(text)
        else:
            self._confirmed.setText("Escuchando…\n" + text[-320:])
            self._confirmed.setVisible(bool(text.strip()))

    def clear_capture(self) -> None:
        self._capturing = {}
        self._live_text = ""
        self._confirmed.clear()
        self._confirmed.hide()
        self.capture.clear_highlights()

    @Slot(str)
    def memory_ingested(self, meeting_id: str):
        if not self._projects or not meeting_id:
            return
        options, self._capturing = self._capturing, {}
        folder = self._snapshot.session_dir
        fields = dict(
            project=options.get("project_id"),
            marks=self.capture.highlights() if options else [],
            live=self._live_text if options else "",
            folder=folder.name if folder else "",
            bill=options.get("mode") in ("live", "realtime", "deferred"),
        )
        if self.memory_hints and options.get("project_id"):
            fields["memory_hints"] = self.memory_hints(options["project_id"])
        if (
            self.halo_contributions
            and options.get("project_id")
            and options.get("mode") in LIVE_MODES
        ):
            try:
                fields["halo_contributions"] = self.halo_contributions(options["project_id"])
            except Exception:
                # Optional Halo history must never prevent the capture from being saved.
                self._diagnostics_label.setText(
                    "No se pudieron recuperar las aportaciones de Halo."
                )
        store, controller = self._projects, self._controller
        self._jobs.submit("project-finish", lambda: store.finish(controller, meeting_id, **fields))

    def _project_finished(self, request, kind, value, error):
        if kind == "project-finish":
            if error:
                self._diagnostics_label.setText("No se pudo completar el proyecto. " + str(error))
                self._diagnostics_label.show()
            self.library.invalidate_catalog()

    def set_preview(self) -> None:
        self.capture.set_preview()
        self._preferences.use_temporary_indicator()
        self._notice.setText("Simulación sin micrófono, archivos de audio ni conexión a OpenAI.")

    @Slot()
    def _compact(self) -> None:
        if self._controller.snapshot.has_active_work and not self._exiting:
            self.hide()
            self.compactRequested.emit()

    def _diagnose(self, source: str) -> None:
        self._diagnostics_label.setText(
            "Consultando dispositivos…" if source == "devices" else "Comprobando la señal…"
        )
        self._diagnostics_label.show()
        self.diagnosticsRequested.emit(source)

    @property
    def _mode(self) -> SourceMode:
        button = self._sources.checkedButton()
        assert isinstance(button, SourceChoice)
        return button.mode

    @Slot()
    def _show_sources(self) -> None:
        self.capture.set_source_mode(self._mode)
        self._show_selector(
            self._selectors["microphone"], self._mode is not SourceMode.SYSTEM_AUDIO
        )
        self._show_selector(
            self._selectors["system audio"], self._mode is not SourceMode.MICROPHONE
        )
        self.sync_live_devices()
        if self._monitor.saved_audio:
            self._monitor.source.setText("Audio guardado")
            self._monitor.source.setToolTip("")
            self._devices.hide()
            return
        opened = self._snapshot.opened_sources if self._snapshot.has_active_work else ()
        labels = {"microphone": "Micrófono", "system audio": "Sistema", "system_audio": "Sistema"}
        description = "\n".join(f"{labels.get(s.label, s.label)}: {s.device_name}" for s in opened)
        text = description or SOURCE_LABELS[self._mode]
        self._monitor.source.setText(text)
        self._monitor.source.setToolTip(escape(text))
        self._devices.setText(description)
        self._devices.setVisible(any(len(line) > 38 for line in description.splitlines()))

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
            if self._controller.project_scope:
                self._questions._whole_library.hide()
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
        if (
            snapshot.has_active_work
            or snapshot.session_id != self._snapshot.session_id
            or snapshot.session_dir != self._snapshot.session_dir
        ):
            self._retry_invalidated = False
        self._snapshot = snapshot
        state = snapshot.state
        self.library.set_application_state(state)
        self.capture.apply_snapshot(snapshot)
        self.project_bar.setEnabled(not snapshot.has_active_work)
        self.library.project_selector.setEnabled(not snapshot.has_active_work)
        self._monitor.set_state(state)
        self._show_sources()
        self._options.setVisible(not snapshot.has_active_work)
        self._live_panel.setVisible(snapshot.has_active_work)
        if snapshot.has_active_work:
            self._diagnostics_label.hide()
            help_text = "Arrastrá el indicador para moverlo. Hacé clic para volver a Here."
            if state in (ApplicationState.RECORDING, ApplicationState.PAUSED):
                help_text += " Con el botón derecho podés pausar, reanudar o guardar."
            elif state in (ApplicationState.PROCESSING, ApplicationState.STOPPING):
                help_text += " Si cancelás el procesamiento, se conserva el audio."
            self._live_help.setText(help_text)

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
        self._detail_label.setVisible(bool(detail) and not self._retry_invalidated)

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
        self._pause_button.setVisible(recording)
        self._cancel_button.setText(
            "Cancelar procesamiento"
            if state in {ApplicationState.STOPPING, ApplicationState.PROCESSING}
            else "Cancelar"
        )
        self._pause_button.setText("Reanudar" if state is ApplicationState.PAUSED else "Pausar")
        self._pause_button.setIcon(
            icon("play" if state is ApplicationState.PAUSED else "pause", self._theme.secondary)
        )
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
            snapshot.recoverable
            and not self._retry_invalidated
            and state in {ApplicationState.FAILED, ApplicationState.CANCELLED}
        )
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

        def start():
            options = self.capture_options()
            if options["mode"] in LIVE_MODES and not self.capture.valid_interval():
                raise ValueError("Elegí un intervalo de 15 a 900 segundos.")
            if options["remaining_seconds"] == 0:
                raise ValueError(
                    "Se alcanzó el tope del proyecto. Elegí Solo grabar o ajustá el tope."
                )
            self.accept_live_text("")
            self.capture.set_budget(options["remaining_seconds"])
            self._capturing = options
            try:
                self._controller.start_recording(self._mode)
            except Exception:
                self._capturing = {}
                raise

        self._invoke(start, on_error=on_error)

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
        for button in [
            self._start_button,
            self._retry_button,
            *self._diagnostic_buttons,
            *self._sources.buttons(),
            *self._selectors.values(),
            self._refresh,
        ]:
            button.setEnabled(idle)
        for widget in [*self._live_selectors.values(), self._live_refresh]:
            widget.setEnabled(not self._background_busy and not self._exiting)
        self.library.recovery.set_idle(idle)
        if self._exiting:
            self._cancel_button.setEnabled(False)
            self._pause_button.setEnabled(False)
            self._detail_label.setText("Guardando y cerrando…")
            self._detail_label.show()

    def set_diagnostics(self, value, error=None):
        if error is not None:
            text = f"Error de audio: {_display_error(error)}"
        elif isinstance(value, tuple):
            names = {"microphone": "Micrófono", "system audio": "Sistema"}
            text = " · ".join(
                f"{names.get(item.source, item.source)}: {item.name}" for item in value
            )
        else:
            signal = "Señal detectada" if value.has_signal else "Sin señal"
            text = f"{value.device.name}: {signal} ({value.duration_seconds:g} s)"
        self._diagnostics_label.setText(text or "No se encontraron dispositivos.")
        self._diagnostics_label.show()

    def set_recovery_error(self, error):
        """A failed explicit retry leaves the current selection available to try again."""
        self.library.recovery.show_error(_display_error(error))

    def invalidate_recovery(self) -> None:
        self.library.recovery.populate([], "")
        if self._snapshot.recoverable:
            self._retry_invalidated = True
            self._retry_button.hide()
            self._detail_label.hide()

    def set_recovery(self, candidates, error=None):
        self.library.recovery.populate(candidates or [], _display_error(error) if error else "")
        if (
            self._retry_invalidated
            and not error
            and any(
                candidate.can_retry and candidate.session_dir == self._snapshot.session_dir
                for candidate in candidates or ()
            )
        ):
            self._retry_invalidated = False
            self.set_snapshot(self._snapshot)
        self._update_enabled()

    @Slot(float)
    def set_audio_level(self, level: float) -> None:
        if self._snapshot.state is ApplicationState.RECORDING:
            self._monitor.set_level(level)
            self.capture.set_level(level)

    @Slot()
    def _toggle_pause(self) -> None:
        if self._snapshot.state is ApplicationState.PAUSED:
            self._controller.resume_recording()
        elif self._snapshot.state is ApplicationState.RECORDING:
            self._controller.pause_recording()

    @Slot()
    def _confirm_cancel(self) -> None:
        confirm_cancellation(
            self,
            self._controller,
            processing=self._snapshot.state
            in {ApplicationState.STOPPING, ApplicationState.PROCESSING},
        )

    @Slot()
    def _choose_accent(self) -> None:
        IndicatorDialog(self._preferences, self).open()

    @Slot()
    def _update_accent_button(self) -> None:
        color = self._preferences.accent.name()
        description = f"Color {color} · Transparencia {self._preferences.transparency} %"
        for button in (self._color_button, self._live_color):
            button.setIcon(icon("swatch", color))
            button.setAccessibleDescription(description)
            button.setToolTip(description)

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
