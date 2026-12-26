"""Plain-text library presentation over operation-owned background jobs."""

from __future__ import annotations

import json
from collections.abc import Callable
from concurrent.futures import Future
from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime, time, timezone
from html import escape
from pathlib import Path
from threading import Event, Lock
from urllib.parse import urlsplit

from here.application.composition import RootAdmissionError
from here.intelligence.assistant_types import CATEGORIES
from here.memory.database import IntegrityFailure, UnsupportedSchema
from here.memory.models import (
    Citation,
    CitationTarget,
    MeetingDetail,
    MeetingPage,
    MeetingPatch,
    MeetingQuery,
    MeetingStatus,
    MeetingSummary,
    SearchHit,
    SearchPage,
    SearchQuery,
)
from here.memory.portability import (
    ExportCancelled,
    ExportResult,
    ImportCancelled,
    ImportReport,
    InsufficientSpace,
    InvalidPackage,
    MarkdownExportResult,
    PartialMarkdownExport,
)
from here.memory.projects import clean_halo_contributions, is_private
from here.memory.search import normalize_query_text
from here.memory.service import Conflict, InvalidInput, NotFound
from here.ui.assistant_dialog import NAMES
from here.ui.bridge import BackgroundJobs
from here.ui.clips import ClipPanel
from here.ui.contract import ApplicationState, ApplicationUiAdapter, VisualController
from here.ui.identity import icon
from here.ui.library_recovery import RecoveryBar
from here.ui.library_rows import (
    ROW_ROLE,
    MeetingDelegate,
    MeetingList,
    MeetingRow,
    Passage,
    PassageDelegate,
    PassageList,
)
from here.ui.playback_widget import PlaybackWidget
from here.ui.project_memory import MemoryDialog
from here.ui.projects import edit_meetings, populate
from here.ui.recording_delete import SelectionDeletion, confirm_recording, delete_selection
from here.ui.theme import ChoiceBox, desktop_theme, draw_chevron
from PySide6.QtCore import QDate, QItemSelectionModel, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDateEdit,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

_NO_DATE = QDate(1900, 1, 1)
_DETAIL_READS = frozenset({"library-detail", "library-citation"})
_AUXILIARY_READS = _DETAIL_READS | {"library-participants"}
_EXPORT_PACKAGE_FILTER = "Paquetes de here (*.here.zip)"
_EXPORT_MARKDOWN_FILTER = "Documentos Markdown (*.md)"
_IMPORT_PACKAGE_FILTER = "Paquetes de here (*.zip)"
_IMPORT_STATUS = {
    "inserted": "Importada",
    "unchanged": "Sin cambios",
    "conflict": "Conflicto",
    "rejected": "Rechazada",
}
_IMPORT_REASON = {
    "local_io": "Falló una operación local de almacenamiento",
    "local_recovery_pending": "Recuperación local pendiente",
    "batch_stopped": "Se detuvo el lote",
    "suppressed": "Reunión suprimida",
    "different_meeting": "El identificador corresponde a otra reunión",
    "audio_unavailable": "Audio local no disponible",
    "destination_exists": "Ya existe el destino local",
    "participant_exists": "Ya existe un participante con ese identificador",
    "catalog_identity_exists": "Ya existe un registro con ese identificador",
}
_STATUS_LABELS = {
    MeetingStatus.RECORDING: "Grabando",
    MeetingStatus.PROCESSING: "Procesando",
    MeetingStatus.COMPLETED: "Completada",
    MeetingStatus.FAILED: "Fallida",
    MeetingStatus.CANCELLED: "Cancelada",
    MeetingStatus.INTERRUPTED: "Interrumpida",
}


def _label(text=""):
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    return label


class _Notice(QLabel):
    """Reserve space only for messages that have something to show."""

    def __init__(self) -> None:
        super().__init__()
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setWordWrap(True)
        self.hide()

    def setText(self, text: str) -> None:  # noqa: N802
        super().setText(text)
        self.setVisible(bool(text))

    def clear(self) -> None:
        self.setText("")


def _duration(value):
    if value is None:
        return "Duración desconocida"
    seconds = value // 1000
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def _date(value):
    if value is None:
        return "Fecha desconocida"
    return datetime.fromisoformat(value).astimezone().strftime("%d/%m/%Y %H:%M")


_HALO_CATEGORIES = dict(zip(CATEGORIES, NAMES, strict=True))


def _speaker_parts(key: str | None) -> tuple[str, str]:
    raw = (key or "").strip()
    if raw.startswith("["):
        try:
            match json.loads(raw):
                case [str(scope), str(label)]:
                    return scope, label.strip()
        except (ValueError, RecursionError):
            pass
    return "", raw


def _fallback_speaker_label(speaker_key: str | None, *, multi_chunk: bool) -> str:
    scope, label = _speaker_parts(speaker_key)
    if not label:
        return ""
    if not scope:
        label = label.removeprefix("Speaker ")
    base = label if label.startswith(("Hablante ", "Speaker ")) else f"Hablante {label}"
    if multi_chunk and scope.startswith("chunk:"):
        return f"{base} · Bloque {scope.removeprefix('chunk:')}"
    return base


def _timing(segment):
    if segment.start_ms is None and segment.end_ms is None:
        return "Sin tiempo medido"
    start = _duration(segment.start_ms) if segment.start_ms is not None else "Inicio desconocido"
    end = _duration(segment.end_ms) if segment.end_ms is not None else "Fin desconocido"
    return f"{start} – {end}"


class _DateFilter(QDateEdit):
    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        draw_chevron(self)

    def focusNextPrevChild(self, forward):  # noqa: N802
        # Date sections are not separate stops in the library's control order.
        # The unset special value has no section to advance to.
        return QWidget.focusNextPrevChild(self, forward)


class _PortableProgress:
    """Share only the latest measured byte count with the Qt thread."""

    def __init__(self):
        self.cancelled = Event()
        self._lock = Lock()
        self._bytes: int | None = None

    def report(self, byte_count: int) -> None:
        with self._lock:
            self._bytes = byte_count

    def latest(self) -> int | None:
        with self._lock:
            return self._bytes


class LibraryView(QWidget):
    """Render canonical pages; stale requests cannot mutate the current view."""

    projectChanged = Signal(str)
    assistantContextRevoked = Signal()
    meeting_selected = Signal(str)
    segment_selected = Signal(object)
    recording_requested = Signal()
    ask_requested = Signal(tuple)
    extraction_requested = Signal(str)
    playback_released = Signal()
    _closing = Signal()

    def __init__(
        self,
        controller: VisualController,
        jobs: BackgroundJobs,
        parent=None,
        *,
        intelligence_available: bool = False,
    ):
        super().__init__(parent)
        self._controller = controller
        self._projects = getattr(controller, "projects", None)
        self._project_id = "general"
        self._group = None
        self._attributes: dict[str, dict] = {}
        self._detail_attributes: Future[dict] | None = None
        self._jobs = jobs
        self._closed = False
        self._started = False
        self._generation = 0
        self._detail_generation = 0
        self._citation_generation = 0
        self._participant_generation = 0
        self._requests: dict[str, tuple[int, int]] = {}
        self._deletion_jobs: set[int] = set()
        self._read_workers: dict[int, str] = {}
        self._pending_reads: dict[str, tuple[Callable[[], object], int]] = {}
        self._cursor = None
        self._query = MeetingQuery()
        self._items: list[MeetingSummary | SearchHit] = []
        self._detail: MeetingDetail | None = None
        self._historical = False
        self._detail_notice = ""
        self._speaker_names: dict[tuple[str, str], str] = {}
        self._loading = False
        self._restore_selection: frozenset[str] = frozenset()
        self._portable_job: tuple[int, _PortableProgress] | None = None

        self._theme = desktop_theme()
        self._search = QLineEdit()
        self._search.setClearButtonEnabled(True)
        self._search.addAction(
            icon("search", desktop_theme().secondary), QLineEdit.ActionPosition.LeadingPosition
        )
        self._search.setAccessibleName("Buscar en la biblioteca")
        self._search.setPlaceholderText("Buscar reuniones y transcripciones")
        self._from = self._date_control("Desde: fecha de inicio")
        self._to = self._date_control("Hasta: fecha de fin exclusiva")
        self._status = ChoiceBox()
        self._status.setAccessibleName("Filtrar por estado")
        self._status.addItem("Todos los estados", None)
        for status, title in _STATUS_LABELS.items():
            self._status.addItem(title, status)
        self._participant = ChoiceBox()
        self._participant.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._participant.setAccessibleName("Filtrar por participante")
        self._participant.addItem("Todos los participantes", None)
        self._partial = QCheckBox("Incluir transcripciones parciales")
        self._partial.setAccessibleName("Incluir transcripciones parciales")
        self._filters_button = QPushButton(icon("controls", self._theme.secondary), "Filtros")
        self._filters_button.setAccessibleName("Filtros de biblioteca")
        self._filters_button.setObjectName("libraryFilters")
        self._filters_button.setCheckable(True)
        self._filters = QFrame()
        self._filters.setProperty("role", "panel")
        self._filters.hide()
        self._filters_button.toggled.connect(self._filters.setVisible)
        filters = QGridLayout(self._filters)
        filters.setContentsMargins(14, 9, 14, 10)
        filters.setVerticalSpacing(5)
        filters.setHorizontalSpacing(12)
        for i, (title, control) in enumerate(
            (
                ("Desde", self._from),
                ("Hasta (exclusiva)", self._to),
                ("Estado", self._status),
                ("Participante", self._participant),
            )
        ):
            label = _label(title)
            label.setProperty("role", "note")
            label.setWordWrap(False)
            label.setBuddy(control)
            filters.addWidget(label, 0, i)
            filters.addWidget(control, 1, i)
            filters.setColumnStretch(i, 3 if i == 3 else 2)
        filters.addWidget(self._partial, 2, 0, 1, 4)

        self._message = _Notice()
        self._warning = _Notice()
        self._participant_warning = _Notice()
        self._participant_retry = QPushButton("Reintentar participantes")
        self._participant_retry.setAccessibleName("Reintentar carga de participantes")
        self._participant_retry.clicked.connect(self._load_participants)
        self._participant_retry.hide()
        self._record = QPushButton("Iniciar grabación")
        self._record.setAccessibleName("Iniciar grabación")
        self._record.clicked.connect(self.recording_requested)
        self._clear = QPushButton("Limpiar filtros")
        self._clear.setAccessibleName("Limpiar filtros de búsqueda")
        self._clear.clicked.connect(self.clear_filters)
        self._retry = QPushButton("Reintentar consulta")
        self._retry.setAccessibleName("Reintentar consulta de biblioteca")
        self._retry.clicked.connect(self.refresh)

        self._results = MeetingList()
        self._results.setObjectName("meetingList")
        self._results.setAccessibleName("Resultados de reuniones de biblioteca")
        self._results.setAccessibleDescription(
            "Abrí con Enter o doble clic. Usá clic derecho o Mayús+F10 para exportar o eliminar."
        )
        self._results.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._results.customContextMenuRequested.connect(self._selection_menu)
        self._results.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._results.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._results.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._results.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self._results.setTabKeyNavigation(False)
        self._results.setShowGrid(False)
        self._results.setMouseTracking(True)
        self._results.verticalHeader().hide()
        self._results.verticalHeader().setDefaultSectionSize(72)
        self._results.horizontalHeader().hide()
        self._results.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self._results.setItemDelegate(MeetingDelegate(self._results))
        self._results.cellActivated.connect(self._open_row)
        self._open = QPushButton("Abrir")
        self._open.setObjectName("openMeeting")
        self._open.setAccessibleName("Abrir la reunión seleccionada")
        self._open.clicked.connect(self._open_selected)
        self._more = QPushButton("Cargar más")
        self._more.setAccessibleName("Cargar más resultados")
        self._more.clicked.connect(self._continue)
        self._ask = QPushButton("Preguntar")
        self._ask.setAccessibleName("Preguntar")
        self._ask.setProperty("role", "primary")
        self._ask.clicked.connect(self._ask_selected)
        self._ask.setVisible(intelligence_available)

        self._export = QPushButton("Exportar")
        self._export.setAccessibleName("Exportar selección de reuniones")
        self._export.clicked.connect(self._choose_export)
        self._import = QPushButton("Importar")
        self._import.setAccessibleName("Importar paquete de reuniones")
        self._import.clicked.connect(self._choose_import)
        self._portable_cancel = QPushButton("Cancelar transferencia")
        self._portable_cancel.setAccessibleName("Cancelar transferencia")
        self._portable_cancel.clicked.connect(self._cancel_portable_job)
        self._portable_cancel.hide()
        self._portable_progress = _Notice()
        self._portable_report = QListWidget()
        self._portable_report.setAccessibleName("Resultado por reunión")
        self._portable_report.setMaximumHeight(120)
        self._portable_report.hide()
        self._portable_timer = QTimer(self)
        self._portable_timer.setInterval(50)
        self._portable_timer.timeout.connect(self._show_portable_progress)

        self._detail_panel = QFrame()
        self._detail_panel.setObjectName("readingPanel")
        self._detail_panel.setProperty("role", "panel")
        self._detail_message = _Notice()
        self._citation_message = _Notice()
        self._participants = _label()
        self._participants.setProperty("role", "note")
        self._participants.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._transcript = PassageList()
        self._transcript.setObjectName("passages")
        self._transcript.setMouseTracking(True)
        self._transcript.setWordWrap(True)
        self._transcript.setResizeMode(QListWidget.ResizeMode.Adjust)
        self._transcript.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._transcript.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self._transcript.setAccessibleName("Transcripción original por segmentos")
        self._transcript.setAccessibleDescription(
            "Presioná Enter para consultar el audio del fragmento."
        )
        self._transcript.setItemDelegate(PassageDelegate(self._transcript))
        self._transcript.itemActivated.connect(self._select_segment)
        self._transcript.itemClicked.connect(self._select_segment)
        self._revision_badge = _Notice()
        self._revision_badge.setProperty("role", "note")
        self._revision = ChoiceBox()
        self._revision.setAccessibleName("Elegir revisión de la transcripción")
        self._revision.currentIndexChanged.connect(self._revision_changed)
        self._revision.hide()
        self._current_revision = QPushButton("Abrir revisión actual")
        self._current_revision.setAccessibleName("Abrir revisión actual")
        self._current_revision.clicked.connect(self._open_current_revision)
        self._current_revision.hide()
        self._playback = PlaybackWidget(self._detail_panel)
        self._playback.source_released.connect(self.playback_released)
        self._playback.hide()
        self._title = QLineEdit()
        self._title.setObjectName("readerTitle")
        self._title.setPlaceholderText("Sin título")
        self._title.setAccessibleName("Editar título de reunión")
        self._title.setToolTip("Editar título de reunión")
        edit = self._title.addAction(
            icon("pencil", self._theme.secondary), QLineEdit.ActionPosition.TrailingPosition
        )
        edit.setText("Editar título")
        edit.triggered.connect(self._edit_title)
        self._save = QPushButton("Guardar título")
        self._save.setAccessibleName("Guardar título de reunión")
        self._save.clicked.connect(self._save_title)
        self._save.hide()
        self._delete_request: int | None = None
        self._delete_dialog: QDialog | None = None
        self._delete_notice = _Notice()
        self._delete = QPushButton(icon("trash", self._theme.danger), "Eliminar")
        self._delete.setObjectName("deleteRecordingButton")
        self._delete.setAccessibleName("Eliminar grabación")
        self._delete.setToolTip("Eliminar esta grabación de la biblioteca")
        self._delete.setProperty("role", "danger")
        self._delete.clicked.connect(self._prepare_delete)
        self._title.textChanged.connect(self._title_changed)
        self._export_markdown = QPushButton("Markdown")
        self._export_markdown.setToolTip("Exportar la reunión actual a Markdown")
        self._export_markdown.setAccessibleName("Exportar Markdown de la reunión")
        self._export_markdown.clicked.connect(self._choose_markdown_export)
        self._close = QPushButton("Reuniones")
        self._close.setAccessibleName("Cerrar detalle de reunión")
        self._close.setToolTip("Volver a la lista de reuniones")
        self._close.clicked.connect(self._back_to_list)
        self._extract = QPushButton("Extraer")
        self._extract.clicked.connect(self._extract_detail)
        self._intelligence_available = intelligence_available
        self._extract.setEnabled(False)
        self._extract.setAccessibleName("Extraer")
        self._extract.setToolTip("Extraer tareas, decisiones y bloqueos")
        self._expand = QPushButton()
        self._expand.setObjectName("toggleListButton")
        self._expand.setCheckable(True)
        self._expand.setAccessibleName("Ocultar lista de reuniones")
        self._expand.toggled.connect(self._layout_reader)
        self._copy = QPushButton("Copiar")
        self._copy.setAccessibleName("Copiar texto de la transcripción visible")
        self._copy.setToolTip("Copiar el texto original de esta revisión")
        self._copy.clicked.connect(self._copy_transcript)
        self._copy_timer = QTimer(self)
        self._copy_timer.setSingleShot(True)
        self._copy_timer.timeout.connect(self._reset_copy)
        self._detail_panel.hide()
        self._results.itemSelectionChanged.connect(self._update_portable_actions)
        self.recovery = RecoveryBar()
        self._setup_layout()
        self._layout_reader()
        self._update_portable_actions()
        order = (
            self._search,
            self._filters_button,
            self._from,
            self._to,
            self._status,
            self._participant,
            self._partial,
            self._clear,
            self._results,
            self._open,
            self._more,
            self._transcript,
            self._title,
            self._save,
            self._delete,
            self._revision,
            self._copy,
            self._current_revision,
            self._extract,
            self._export_markdown,
            self._close,
            self._expand,
            self._export,
            self._import,
            self._ask,
            self._portable_cancel,
            self._portable_report,
        )
        for previous, following in zip(order, order[1:]):
            QWidget.setTabOrder(previous, following)

        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(200)
        self._debounce.timeout.connect(self._request_first)
        self._search.textChanged.connect(self._query_changed)
        self._from.dateChanged.connect(self._query_changed)
        self._to.dateChanged.connect(self._query_changed)
        self._status.currentIndexChanged.connect(self._query_changed)
        self._participant.currentIndexChanged.connect(self._query_changed)
        self._partial.toggled.connect(self._query_changed)
        self._jobs.finished.connect(self._finished)
        self._jobs.settled.connect(self._read_settled)
        if isinstance(controller, ApplicationUiAdapter):
            self._jobs.busyChanged.connect(self._update_delete_button)

    def _setup_layout(self) -> None:
        control: QWidget
        for button, glyph in (
            (self._ask, "chat"),
            (self._import, "import"),
            (self._export, "export"),
            (self._close, "back"),
            (self._expand, "split"),
            (self._export_markdown, "export"),
            (self._copy, "copy"),
            (self._extract, "extract"),
        ):
            if button is self._ask:
                button.setIcon(icon(glyph, "#ffffff"))
            else:
                button.setIcon(icon(glyph, self._theme.secondary))
                button.setProperty("role", "quiet")
        self._import.setToolTip("Importar un paquete de reuniones")
        self._export.setToolTip("Exportar las reuniones seleccionadas")
        self._clear.setProperty("role", "quiet")
        self._clear.setText("Limpiar")
        self._record.setProperty("role", "primary")
        self._open.setProperty("role", "primary")
        self._more.setProperty("role", "quiet")
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        scroll.setWidgetResizable(True)
        page = QWidget()
        page.setObjectName("libraryPage")
        scroll.setWidget(page)
        root.addWidget(scroll)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(26, 16, 26, 20)
        layout.setSpacing(12)
        top = QHBoxLayout()
        self._heading = _label("Reuniones")
        self._heading.setProperty("role", "title")
        self._heading.setWordWrap(False)
        self._count = _label()
        self._count.setObjectName("libraryCount")
        self._count.setWordWrap(False)
        self._count.setFixedHeight(24)
        for control in (self._heading, self._count, self._close, self._expand):
            top.addWidget(control)
        top.addStretch()
        for control in (
            self._import,
            self._export,
            self._export_markdown,
            self._extract,
            self._ask,
        ):
            top.addWidget(control)
        layout.addLayout(top)
        self._workspace = QWidget()
        tools = QHBoxLayout(self._workspace)
        tools.setContentsMargins(0, 0, 0, 0)
        self.project_selector = ChoiceBox()
        self.project_selector.setAccessibleName("Proyecto de biblioteca")
        self.project_selector.setMinimumWidth(150)
        self.project_selector.setMaximumWidth(200)
        self.project_selector.currentIndexChanged.connect(
            lambda: self.projectChanged.emit(self.project_selector.currentData())
        )
        tools.addWidget(self.project_selector)
        self._favorites = QCheckBox("Favoritas")
        self._favorites.toggled.connect(self.refresh)
        tools.addWidget(self._favorites)
        tools.addStretch()
        self._group_button = QPushButton("Ver grupo")
        self._organize = QPushButton("Organizar")
        self._audio_import = QPushButton("Importar audio")
        memory = QPushButton("Memoria")
        for control, action in [
            (self._group_button, self._toggle_group),
            (self._organize, self._edit_meetings),
            (self._audio_import, self._choose_audio),
            (memory, self._memory),
        ]:
            control.setProperty("role", "quiet")
            control.clicked.connect(
                lambda checked=False, action=action: self._project_action(action)
            )
            tools.addWidget(control)
        self._group_button.hide()
        self._workspace.setVisible(self._projects is not None)
        self.setAcceptDrops(self._projects is not None)
        layout.addWidget(self._workspace)
        self._query_panel = QWidget()
        query = QVBoxLayout(self._query_panel)
        query.setContentsMargins(0, 0, 0, 0)
        query.setSpacing(10)
        search = QHBoxLayout()
        search.addWidget(self._search, 1)
        search.addWidget(self._clear)
        search.addWidget(self._filters_button)
        query.addLayout(search)
        query.addWidget(self._filters)
        query.addWidget(self._warning)
        query.addWidget(self._participant_warning)
        query.addWidget(self._participant_retry)
        layout.addWidget(self._query_panel)
        for control in (self._record, self._clear, self._retry, self._more):
            control.hide()

        panes = QHBoxLayout()
        panes.setSpacing(14)
        self._list_panel = QWidget()
        listing = QVBoxLayout(self._list_panel)
        listing.setContentsMargins(0, 0, 0, 0)
        listing.setSpacing(8)
        self._message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._message.setProperty("role", "heading")
        listing.addWidget(self._message)
        listing.addWidget(self._record, 0, Qt.AlignmentFlag.AlignHCenter)
        listing.addWidget(self._retry, 0, Qt.AlignmentFlag.AlignHCenter)
        self._results.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        self._results.setMinimumHeight(100)
        listing.addWidget(self._results, 1)
        footer = QHBoxLayout()
        self._selection = _Notice()
        self._selection.setProperty("role", "note")
        footer.addWidget(self._selection)
        footer.addStretch()
        footer.addWidget(self._more)
        footer.addWidget(self._open)
        listing.addLayout(footer)
        panes.addWidget(self._list_panel)
        panes.addWidget(self._detail_panel, 1)
        layout.addLayout(panes, 1)
        query.addWidget(self.recovery)
        progress = QHBoxLayout()
        progress.addWidget(self._portable_progress, 1)
        progress.addWidget(self._portable_cancel)
        layout.addLayout(progress)
        layout.addWidget(self._portable_report)
        layout.addWidget(self._delete_notice)

        detail = QVBoxLayout(self._detail_panel)
        detail.setContentsMargins(1, 12, 1, 10)
        detail.setSpacing(6)
        heading = QHBoxLayout()
        heading.setContentsMargins(12, 0, 16, 0)
        heading.addWidget(self._title, 1)
        heading.addWidget(self._save)
        heading.addWidget(self._delete)
        detail.addLayout(heading)
        self._metadata = _Notice()
        self._metadata.setProperty("role", "note")
        for control in (self._metadata, self._participants, self._detail_message):
            control.setContentsMargins(19, 0, 18, 0)
            detail.addWidget(control)
        self._clips = None
        if self._projects:
            self._clips = ClipPanel(
                self._detail_panel, controller=self._controller, jobs=self._jobs
            )
            self._clips.hide()
            self._clips.source_released.connect(self.playback_released)
            self._clips.imported.connect(self._audio_imported)
            self._clips.refreshed.connect(self._clip_refresh)
            self._clips.segment_changed.connect(self._sync_segment)
            self._clips.highlightsChanged.connect(self.assistantContextRevoked)
            detail.addWidget(self._clips)
        reader = QHBoxLayout()
        reader.setContentsMargins(19, 2, 12, 0)
        self._transcript_heading = _label("Transcripción")
        self._transcript_heading.setProperty("role", "heading")
        reader.addWidget(self._transcript_heading)
        reader.addWidget(self._revision)
        reader.addStretch()
        self._halo_toggle = QPushButton()
        self._halo_toggle.setObjectName("haloContributionsToggle")
        self._halo_toggle.setCheckable(True)
        self._halo_toggle.hide()
        reader.addWidget(self._halo_toggle)
        reader.addWidget(self._copy)
        detail.addLayout(reader)
        self._halo_list = QListWidget()
        self._halo_list.setObjectName("haloContributionsList")
        self._halo_list.setAccessibleName("Aportaciones de Halo")
        self._halo_list.setWordWrap(True)
        self._halo_list.setMaximumHeight(160)
        self._halo_list.hide()
        self._halo_toggle.toggled.connect(self._halo_list.setVisible)
        self._halo_list.itemClicked.connect(self._seek_halo)
        self._halo_list.itemActivated.connect(self._seek_halo)
        detail.addWidget(self._halo_list)
        if self._clips:
            self._clips.highlightsChanged.connect(self._refresh_halo)
        self._transcript.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        self._transcript.setMinimumHeight(100)
        detail.addWidget(self._transcript, 1)
        revision = QHBoxLayout()
        revision.setContentsMargins(14, 0, 14, 0)
        revision.addWidget(self._revision_badge, 1)
        revision.addWidget(self._current_revision)
        detail.addLayout(revision)
        for control in (self._citation_message, self._playback):
            control.setContentsMargins(14, 0, 14, 0)
            detail.addWidget(control)

    def select_project(self, rows, identity):
        self._project_id = identity
        populate(self.project_selector, rows, identity)
        self._group = None
        self._attributes.clear()
        if self._started:
            self.refresh()
        else:
            # open_target can start detail and citation reads before the first show.
            self.close_detail()

    def _project_action(self, action):
        try:
            action()
        except (ValueError, RuntimeError, OSError) as error:
            self._project_notice(str(error))

    def _project_notice(self, text):
        (self._detail_message if self._detail else self._message).setText(text)

    def _memory(self):
        dialog = MemoryDialog(self._projects, self._project_id, self)
        dialog.openRequested.connect(
            lambda mid: (
                self.open_target(dialog.citation) if dialog.citation else self._open_detail(mid)
            )
        )
        dialog.exec()
        dialog.deleteLater()

    def _current_ids(self):
        return (self._detail.meeting.id,) if self._detail else self._selected_meeting_ids()

    def _edit_meetings(self):
        ids = self._current_ids()
        if edit_meetings(self, self._projects, self._controller, ids):
            self.assistantContextRevoked.emit()
            self.invalidate_catalog()

    def _toggle_group(self):
        self._group = None if self._group else self._attributes[self._current_ids()[0]]["group"]
        self.refresh()

    def _choose_audio(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Importar audio", "", "Audio (*.wav *.flac *.ogg *.mp3)"
        )
        if path:
            self._import_audio(Path(path))

    def dragEnterEvent(self, event):  # noqa: N802
        urls = event.mimeData().urls()
        if self._projects and len(urls) == 1 and urls[0].isLocalFile() and self._can_transfer():
            event.acceptProposedAction()

    def dropEvent(self, event):  # noqa: N802
        urls = event.mimeData().urls()
        if self._projects and len(urls) == 1 and urls[0].isLocalFile():
            self._import_audio(Path(urls[0].toLocalFile()))
            event.acceptProposedAction()

    def _import_audio(self, path):
        if self._projects and self._clips and self._can_transfer() and self._clips.source_settled:
            self._clips.import_file(self._projects.root, path, self._project_id)

    def _audio_imported(self, identity):
        self.refresh()
        self._project_action(lambda: self._open_import(identity))

    def _open_import(self, identity):
        if self._projects and self._projects.get(identity)["project_id"] == self._project_id:
            self._open_detail(identity)

    def _clip_refresh(self, identity):
        self.assistantContextRevoked.emit()
        store, controller = self._projects, self._controller
        assert store is not None
        self._jobs.submit("project-finish", lambda: store.finish(controller, identity))

    def _sync_segment(self, identity):
        for pos in range(self._transcript.count()):
            segment = self._transcript.item(pos).data(Qt.ItemDataRole.UserRole)
            if segment and segment.id == identity:
                self._transcript.setCurrentRow(pos)
                return
        self._transcript.setCurrentRow(-1)

    def _layout_reader(self) -> None:
        reading = not self._detail_panel.isHidden()
        self._results.reading = reading
        can_split = self.width() >= 820
        self._list_panel.setVisible(not reading or (can_split and not self._expand.isChecked()))
        self._list_panel.setMaximumWidth(min(320, self.width() // 4) if reading else 16777215)
        self._query_panel.setVisible(not reading)
        self._close.setVisible(reading)
        self._expand.setVisible(reading and can_split)
        hint = "Mostrar lista" if self._expand.isChecked() else "Ocultar lista"
        self._expand.setText(hint)
        self._expand.setToolTip(hint)
        self._expand.setAccessibleName(hint + " de reuniones")
        for control in (self._heading, self._count, self._export, self._import):
            control.setVisible(not reading)
        self._export_markdown.setVisible(reading)
        self._extract.setVisible(reading and self._intelligence_available)
        self._update_portable_actions()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._layout_reader()

    def _open_selected(self) -> None:
        rows = self._results.selectionModel().selectedRows()
        if len(rows) == 1:
            self._open_row(rows[0].row())

    def _edit_title(self) -> None:
        self._title.setFocus()
        self._title.selectAll()

    def _back_to_list(self) -> None:
        self.close_detail()
        self._results.setFocus()

    def _title_changed(self, text: str) -> None:
        self._save.setVisible(self._detail is not None and text != self._detail.meeting.title)

    def _update_filters(self) -> None:
        count = sum(
            (
                self._from.date() != _NO_DATE,
                self._to.date() != _NO_DATE,
                self._status.currentData() is not None,
                self._participant.currentData() is not None,
                self._partial.isChecked(),
            )
        )
        self._filters_button.setText(f"Filtros · {count}" if count else "Filtros")
        self._filters_button.setAccessibleName(self._filters_button.text())
        self._clear.setVisible(bool(count or self._search.text()))

    @staticmethod
    def _date_control(name):
        control = _DateFilter()
        control.setAccessibleName(name)
        control.setMinimumDate(_NO_DATE)
        control.setSpecialValueText("Sin límite")
        control.setDate(_NO_DATE)
        control.setCalendarPopup(True)
        return control

    def showEvent(self, event):  # noqa: N802
        super().showEvent(event)
        if not self._started:
            self._started = True
            self._load_participants()
            self.refresh()

    def _submit(self, kind, operation, generation):
        if self._closed or self._deletion_jobs:
            return
        if kind == "library-page" and not self._auxiliary_running():
            # Preserve latest-page responsiveness while an older PAGE is running.
            # This intentionally does not serialize page/page backend operations.
            self._pending_reads.pop(kind, None)
            self._start_read(kind, operation, generation)
        elif kind == "library-page" or kind in _AUXILIARY_READS:
            self._pending_reads[kind] = (operation, generation)
            self._dispatch_pending_reads()
        else:
            self._start_job(kind, operation, generation)

    def _start_job(self, kind, operation, generation):
        request = self._jobs.submit(kind, operation)
        if request is not None:
            self._requests[kind] = (request, generation)
        return request

    def _start_read(self, kind, operation, generation):
        request = self._start_job(kind, operation, generation)
        if request is not None:
            self._read_workers[request] = kind

    def _auxiliary_running(self):
        return any(kind in _AUXILIARY_READS for kind in self._read_workers.values())

    def _read_generation(self, kind):
        if kind == "library-participants":
            return self._participant_generation
        if kind == "library-citation":
            return self._citation_generation
        if kind in {"library-detail", "library-title", "library-delete-preview"}:
            return self._detail_generation
        return self._generation

    def _dispatch_pending_reads(self):
        if self._closed or self._deletion_jobs or self._auxiliary_running():
            return
        page = self._pending_reads.pop("library-page", None)
        if page is not None:
            operation, generation = page
            if generation == self._generation:
                self._start_read("library-page", operation, generation)
                return
        if self._read_workers:
            return
        while self._pending_reads:
            kind = next(iter(self._pending_reads))
            operation, generation = self._pending_reads.pop(kind)
            if generation == self._read_generation(kind):
                self._start_read(kind, operation, generation)
                return

    def _read_settled(self, request):
        was_read = self._read_workers.pop(request, None) is not None
        if request in self._deletion_jobs:
            self._deletion_jobs.remove(request)
            if not self._deletion_jobs:
                # The ACK precedes B's durable barrier. Only the worker's
                # actual exit permits replacement reads.
                self._load_participants()
                self._request_first()
            self._update_portable_actions()
        elif was_read:
            self._dispatch_pending_reads()

    def _load_participants(self):
        if self._closed or self._deletion_jobs:
            return
        self._participant_generation += 1
        self._participant_retry.setEnabled(False)
        self._submit(
            "library-participants", self._controller.list_participants, self._participant_generation
        )

    def _query_changed(self, *_):
        if self._closed or self._deletion_jobs:
            return
        # Invalidate immediately, including the 200 ms before a replacement is sent.
        self._generation += 1
        self._cursor = None
        self._loading = False
        self._more.hide()
        self.close_detail()
        self._update_filters()
        self._debounce.start()

    @staticmethod
    def _bound(control):
        if control.date() == _NO_DATE:
            return None
        local = datetime.combine(control.date().toPython(), time.min).astimezone()
        return local.astimezone(timezone.utc).isoformat()

    def _make_query(self):
        text = normalize_query_text(self._search.text())
        query_type = SearchQuery if text else MeetingQuery
        status = self._status.currentData()
        return query_type(
            text=text,
            from_utc=self._bound(self._from),
            to_utc=self._bound(self._to),
            statuses=(MeetingStatus(status),) if status is not None else (),
            participant_id=self._participant.currentData(),
            include_partial=self._partial.isChecked(),
        )

    def clear_filters(self):
        controls = (
            self._search,
            self._from,
            self._to,
            self._status,
            self._participant,
            self._partial,
        )
        for control in controls:
            control.blockSignals(True)
        self._search.clear()
        self._from.setDate(_NO_DATE)
        self._to.setDate(_NO_DATE)
        self._status.setCurrentIndex(0)
        self._participant.setCurrentIndex(0)
        self._partial.setChecked(False)
        for control in controls:
            control.blockSignals(False)
        self._update_filters()
        self.refresh()

    def refresh(self):
        if self._closed or self._deletion_jobs:
            return
        self._debounce.stop()
        self._generation += 1
        self.close_detail()
        self._request_first()

    def _request_first(self, *, retain_selection=False):
        if self._closed or self._deletion_jobs:
            return
        self._restore_selection = (
            frozenset(self._selected_meeting_ids()) if retain_selection else frozenset()
        )
        self._query = self._make_query()
        self._cursor = None
        self._attributes.clear()
        self._items.clear()
        self._results.setRowCount(0)
        self._request_page(self._query)

    def _continue(self):
        if self._cursor is not None and not self._loading and not self._closed:
            self._request_page(replace(self._query, cursor=self._cursor))

    def _request_page(self, query):
        self._loading = True
        self._message.setText("Cargando biblioteca…")
        self._warning.clear()
        self._record.hide()
        self._retry.hide()
        self._more.setEnabled(False)
        operation = (
            self._controller.search
            if isinstance(query, SearchQuery)
            else (self._controller.list_meetings)
        )
        store = self._projects
        project, group, favorites = self._project_id, self._group, self._favorites.isChecked()

        def read():
            if store is None:
                return operation(query)
            members = store.members(project)
            allowed = {
                mid: data
                for mid, data in members.items()
                if (not favorites or data.get("favorite"))
                and (not group or data.get("group") == group)
            }
            current = query
            filtered: MeetingPage | SearchPage
            while True:
                page = operation(current)
                if isinstance(page, MeetingPage):
                    filtered = replace(
                        page, items=tuple(m for m in page.items if m.meeting.id in allowed)
                    )
                else:
                    filtered = replace(
                        page, items=tuple(m for m in page.items if m.meeting_id in allowed)
                    )
                if filtered.items or not page.next_cursor:
                    attributes = {
                        mid: allowed[mid]
                        for mid in map(LibraryView._meeting_id, filtered.items)
                        if len(allowed[mid]) > 1
                    }
                    if not attributes and len(filtered.items) == len(page.items):
                        return page
                    return filtered, attributes
                current = replace(current, cursor=page.next_cursor)

        self._submit("library-page", read, self._generation)

    def _finished(self, request, kind, value, error):
        if kind in {"portable-export", "portable-import", "portable-markdown"}:
            self._finish_portable_job(request, kind, value, error)
            return
        if kind == "library-delete" and not self._closed and request == self._delete_request:
            self._finish_delete(value, error)
            return
        if self._closed or kind not in self._requests:
            return
        expected_request, generation = self._requests[kind]
        if request != expected_request or generation != self._read_generation(kind):
            return
        del self._requests[kind]
        if kind == "library-participants":
            self._participant_retry.setEnabled(True)
            if error is not None:
                self._participant_warning.setText(str(error))
                self._participant_retry.show()
            else:
                self._participant_warning.clear()
                self._participant_retry.hide()
                selected = self._participant.currentData()
                options = {participant.id: participant.display_name for participant in value}
                self._participant.blockSignals(True)
                self._participant.clear()
                self._participant.addItem("Todos los participantes", None)
                for identity, name in options.items():
                    self._participant.addItem(name, identity)
                index = self._participant.findData(selected)
                self._participant.setCurrentIndex(index if index >= 0 else 0)
                self._participant.blockSignals(False)
                if self._participant.currentData() != selected:
                    self._query_changed()
        elif kind == "library-page":
            self._loading = False
            if error is not None:
                if (
                    isinstance(error, InvalidInput)
                    and error.reason == "corpus_changed"
                    and self._cursor is not None
                ):
                    self._generation += 1
                    self._request_first()
                    return
                self._message.setText(str(error))
                self._retry.show()
                self._more.setEnabled(True)
                return
            if self._projects and isinstance(value, tuple):
                value, attributes = value
                self._attributes.update(attributes)
            self._render_page(value)
        elif kind == "library-delete-preview":
            self._confirm_delete(value, error)
        elif kind == "library-selection-preview":
            if error is not None or value is None:
                self._delete_notice.setText("No se pudieron verificar las copias de la selección.")
            else:
                self._confirm_selection(*value)
        elif kind == "library-detail":
            # The request and generation checks above own this one-shot result.
            metadata, self._detail_attributes = self._detail_attributes, None
            if error is not None:
                self._detail_message.setText(str(error))
            elif value is None:
                self._detail_message.setText("La reunión ya no está disponible.")
            else:
                if metadata is not None and metadata.done():
                    self._attributes[value.meeting.id] = metadata.result()
                self._render_detail(value)
        elif kind == "library-citation":
            if isinstance(error, RootAdmissionError):
                self._reject_citation(error)
            elif error is not None:
                self._citation_message.setText(str(error))
                self._citation_message.show()
            else:
                self._render_target(value)
            if (
                self._detail
                and self._clips
                and self._clips.isHidden()
                and self._playback.isHidden()
            ):
                self._open_player(self._detail)
        elif kind == "library-title":
            self._save.setEnabled(True)
            if isinstance(error, Conflict):
                detail = self._detail
                if detail is None:
                    return
                identity = detail.meeting.id
                self._open_detail(identity)
                self._detail_notice = "El título cambió. Revisá la versión actual antes de guardar."
                self._detail_message.setText(self._detail_notice)
                # Refresh rows too; never retry the mutation with a newer version.
                self._generation += 1
                self._request_first()
            elif error is not None:
                self._detail_message.setText(str(error))
            else:
                self.refresh()

    def _render_page(self, page):
        restore_selection, self._restore_selection = self._restore_selection, frozenset()
        start = len(self._items)
        self._items.extend(page.items)
        self._cursor = page.next_cursor
        self._results.setRowCount(len(self._items))
        self._results.verticalHeader().setDefaultSectionSize(94 if self._query.text else 72)
        for row, item in enumerate(page.items, start):
            if isinstance(item, SearchHit):
                timing = _timing(item)
                summary = MeetingRow(
                    item.title,
                    _date(item.started_at) + "   ·   " + timing,
                    "",
                    "Texto parcial" if item.partial else "",
                    "search",
                    item.snippet,
                )
                text = f"{item.title}\n{item.snippet}\n{timing}"
            else:
                meeting = item.meeting
                formats = []
                if item.audio_available:
                    formats.append("Audio")
                if meeting.active_revision_id is not None and not self._attributes.get(
                    meeting.id, {}
                ).get("audio_only"):
                    formats.append("Texto parcial" if item.partial else "Texto")
                summary = MeetingRow(
                    meeting.title,
                    _date(meeting.started_at) + "   ·   " + _duration(meeting.duration_ms),
                    _STATUS_LABELS.get(meeting.status, meeting.status.value),
                    "  ·  ".join(formats) if formats else "Sin audio ni texto",
                    "wave" if item.audio_available else "document",
                )
                text = meeting.title
            attrs = self._attributes.get(self._meeting_id(item), {})
            if attrs:
                prefix = ("★ " if attrs.get("favorite") else "") + (
                    "↔ " if attrs.get("group") else ""
                )
                summary = replace(summary, title=prefix + summary.title)
            cell = QTableWidgetItem(text)
            cell.setData(ROW_ROLE, summary)
            description = " · ".join(
                filter(
                    None,
                    (summary.title, summary.when, summary.status, summary.media, summary.snippet),
                )
            )
            cell.setData(Qt.ItemDataRole.AccessibleTextRole, description)
            cell.setToolTip(escape(description))
            self._results.setItem(row, 0, cell)
            if self._meeting_id(item) in restore_selection:
                model = self._results.selectionModel()
                index = self._results.model().index(row, 0)
                flags = QItemSelectionModel.SelectionFlag
                model.select(index, flags.Select | flags.Rows)
        self._count.setText(str(len(self._items)) + ("+" if self._cursor else ""))
        self._count.setAccessibleName(f"{len(self._items)} resultados cargados")
        self._results.setVisible(bool(self._items))
        self._update_portable_actions()
        self._more.setVisible(self._cursor is not None)
        self._more.setEnabled(True)
        self._warning.setText(
            "Búsqueda literal con capacidad limitada (sin FTS5)."
            if getattr(page, "degraded", False)
            else ""
        )
        filtered = self._query != MeetingQuery()
        self._message.setText(
            "" if self._items else ("No hay coincidencias" if filtered else "Aún no hay reuniones")
        )
        self._record.setVisible(not self._items and not filtered)
        self._update_filters()

    def _selected_meeting_ids(self) -> tuple[str, ...]:
        rows = sorted(
            index.row()
            for index in self._results.selectionModel().selectedRows()
            if 0 <= index.row() < len(self._items)
        )
        return tuple(dict.fromkeys(self._meeting_id(self._items[row]) for row in rows))

    def _can_transfer(self) -> bool:
        return (
            not self._closed
            and not self._deletion_jobs
            and self._portable_job is None
            and self._delete_request is None
        )

    def _selection_current(self, ids, generation):
        return (
            self.isVisible()
            and self._detail is None
            and self._can_transfer()
            and self._generation == generation
            and self._selected_meeting_ids() == ids
        )

    def _selection_menu(self, point):
        if self._closed or self._detail is not None:
            return
        table = self._results
        index = table.indexAt(point)
        if not index.isValid() or index.row() >= len(self._items):
            return
        if not isinstance(self._items[index.row()], MeetingSummary):
            return
        if not table.selectionModel().isSelected(index):
            table.selectRow(index.row())
        ids = self._selected_meeting_ids()
        if not ids:
            return
        generation = self._generation
        menu = QMenu(table)
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        heading = "1 grabación" if len(ids) == 1 else f"{len(ids)} grabaciones"
        menu.addAction(heading).setEnabled(False)
        menu.addSeparator()

        def add(label, glyph, callback, *, enabled=True, danger=False):
            color = self._theme.danger if danger else self._theme.ink
            action = menu.addAction(icon(glyph, color), label)
            action.setEnabled(enabled and self._can_transfer())

            def invoke():
                if self._selection_current(ids, generation):
                    callback()

            action.triggered.connect(invoke)

        add(
            "Exportar Markdown por separado…",
            "copy",
            lambda: self._export_selection(ids, generation, combined=False),
        )
        add(
            "Juntar en un Markdown…",
            "document",
            lambda: self._export_selection(ids, generation, combined=True),
            enabled=len(ids) > 1,
        )
        add("Exportar ZIP…", "export", self._choose_export)
        menu.addSeparator()
        add(
            "Eliminar selección…",
            "trash",
            lambda: self._prepare_selection_delete(ids),
            enabled=self._can_delete_selection(),
            danger=True,
        )
        menu.popup(table.viewport().mapToGlobal(point))

    def _export_selection(self, ids, generation, *, combined):
        if any(is_private(self._attributes.get(mid, {})) for mid in ids):
            self._portable_progress.setText(
                "La selección incluye fragmentos privados. Exportá un recorte desde el reproductor."
            )
            return
        if combined:
            path, _ = QFileDialog.getSaveFileName(
                self, "Juntar en un Markdown", "reuniones.md", _EXPORT_MARKDOWN_FILTER
            )
        else:
            path = QFileDialog.getExistingDirectory(self, "Guardar un Markdown por reunión")
        if not path or not self._selection_current(ids, generation):
            return
        export = self._controller.export_selection_markdown
        self._start_portable_job(
            "portable-markdown",
            "Exportando Markdown…",
            lambda _, cancelled: export(ids, Path(path), cancelled, combined=combined),
        )

    def _can_delete_selection(self):
        return self._detail is None and self._delete_allowed()

    def _prepare_selection_delete(self, ids):
        controller = self._controller
        if not isinstance(controller, ApplicationUiAdapter) or not self._can_delete_selection():
            return
        self._delete_notice.clear()
        self._start_job(
            "library-selection-preview",
            lambda: (ids, controller.relocation_deletion_state()),
            self._generation,
        )

    def _confirm_selection(self, ids, state):
        generation = self._generation
        controller = self._controller
        if (
            not isinstance(controller, ApplicationUiAdapter)
            or not self._selection_current(ids, generation)
            or not self._can_delete_selection()
        ):
            return
        meetings = {
            item.meeting.id: item.meeting
            for item in self._items
            if isinstance(item, MeetingSummary)
        }
        if any(mid not in meetings for mid in ids):
            return
        rows = []
        copies = 0
        for mid in ids:
            meeting = meetings[mid]
            copies += state[0].get(mid, 0)
            date = _date(meeting.started_at or meeting.created_at)
            rows.append(
                f"{meeting.title or 'Reunión sin título'}\n"
                f"{date}   ·   {_duration(meeting.duration_ms)}   ·   {mid}"
            )
        dialog = confirm_recording(
            self,
            meetings[ids[0]].title,
            rows[0].split("\n")[-1],
            copies,
            selection=tuple(rows) if len(ids) > 1 else (),
        )
        self._delete_dialog = dialog

        def finished(result):
            self._delete_dialog = None
            if result != QDialog.DialogCode.Accepted or self._closed:
                return
            if not self._selection_current(ids, generation) or not self._can_delete_selection():
                self._delete_notice.setText("La selección cambió o hay otra operación en curso.")
                return
            self._delete_request = self._jobs.submit(
                "library-delete", lambda: delete_selection(ids, controller.delete_selected_meeting)
            )
            self._delete_notice.setText("Eliminando selección…")
            self._update_portable_actions()

        dialog.finished.connect(finished)
        dialog.open()

    def _update_portable_actions(self):
        enabled = self._can_transfer()
        selected = self._selected_meeting_ids()
        count = len(selected)
        ids = self._current_ids()
        self._organize.setEnabled(enabled and bool(ids))
        self._group_button.setVisible(
            bool(self._group or (ids and self._attributes.get(ids[0], {}).get("group")))
        )
        self._group_button.setText("Salir del grupo" if self._group else "Ver grupo")
        self._audio_import.setEnabled(enabled)
        browsing = self._detail_panel.isHidden()
        current = self._detail is not None and not self._historical
        self._ask.setEnabled(browsing or current)
        self._extract.setEnabled(current)
        self._export.setEnabled(enabled and bool(selected))
        self._export.setText(f"Exportar ({count})" if count else "Exportar")
        self._open.setVisible(browsing and len(self._results.selectionModel().selectedRows()) == 1)
        self._open.setEnabled(enabled)
        self._selection.setText(
            f"{count} reuniones seleccionadas" if browsing and count > 1 else ""
        )
        self._import.setEnabled(enabled)
        self._export_markdown.setEnabled(enabled and current)
        self._update_delete_button()

    def _can_delete_recording(self):
        return self._detail is not None and not self._historical and self._delete_allowed()

    def _delete_allowed(self):
        if not isinstance(self._controller, ApplicationUiAdapter):
            return False
        snapshot = self._controller.snapshot
        return (
            self._can_transfer()
            and self._delete_dialog is None
            and not self._jobs.busy
            and not snapshot.has_active_work
            and snapshot.worker_complete
        )

    def _update_delete_button(self, *_):
        self._delete.setVisible(
            isinstance(self._controller, ApplicationUiAdapter)
            and self._detail is not None
            and not self._historical
        )
        self._delete.setEnabled(self._can_delete_recording())

    def _prepare_delete(self):
        if (
            not isinstance(self._controller, ApplicationUiAdapter)
            or not self._can_delete_recording()
        ):
            return
        self._delete_notice.clear()
        self._start_job(
            "library-delete-preview",
            self._controller.relocation_deletion_state,
            self._detail_generation,
        )

    def _confirm_delete(self, state, error):
        if error is not None or state is None:
            self._delete_notice.setText("No se pudieron verificar las copias de la grabación.")
            return
        if not self._can_delete_recording() or not self.isVisible():
            return
        detail = self._detail
        controller = self._controller
        if detail is None or not isinstance(controller, ApplicationUiAdapter):
            return
        meeting = detail.meeting
        generation = self._detail_generation
        date = _date(meeting.started_at or meeting.created_at)
        dialog = confirm_recording(
            self,
            meeting.title,
            f"{date}   ·   {_duration(meeting.duration_ms)}\n{meeting.id}",
            state[0].get(meeting.id, 0),
        )
        self._delete_dialog = dialog
        self._update_delete_button()

        def finished(result):
            self._delete_dialog = None
            self._update_delete_button()
            if result != QDialog.DialogCode.Accepted or self._closed:
                return
            if (
                self._detail_generation != generation
                or self._detail is not detail
                or not self.isVisible()
                or not self._can_delete_recording()
            ):
                self._delete_notice.setText("La selección cambió o hay otra operación en curso.")
                return
            # The standard acknowledgement clears reader requests and stops playback.
            # This result belongs to the deletion itself, independent of the reader.
            self._delete_request = self._jobs.submit(
                "library-delete", lambda: controller.delete_selected_meeting(meeting.id)
            )
            self._delete_notice.setText("Eliminando grabación…")

        dialog.finished.connect(finished)
        dialog.open()

    def _finish_delete(self, result, error):
        self._delete_request = None
        self._update_portable_actions()
        if isinstance(result, SelectionDeletion):
            self._delete_notice.setText(result.summary())
            if not self._deletion_jobs:
                self.refresh()
            return
        if error is not None or result is None:
            self._delete_notice.setText("No se pudo eliminar la grabación. Revisá Ajustes.")
        elif result.status == "completed":
            self._delete_notice.setText("Grabación eliminada.")
        elif result.status == "pending":
            self._delete_notice.setText("Eliminación pendiente. Podés reintentar desde Ajustes.")
        else:
            self._delete_notice.setText("No se pudo eliminar la grabación. Revisá Ajustes.")

    def _choose_export(self):
        ids = self._selected_meeting_ids()
        generation = self._generation
        if not ids or not self._can_transfer():
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Exportar reuniones")
        checkbox = QCheckBox("Incluir audio")
        checkbox.setChecked(True)
        options = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        options.accepted.connect(dialog.accept)
        options.rejected.connect(dialog.reject)
        layout = QVBoxLayout(dialog)
        layout.addWidget(checkbox)
        layout.addWidget(options)
        try:
            accepted = dialog.exec() == QDialog.DialogCode.Accepted.value
            include_audio = checkbox.isChecked()
        finally:
            dialog.deleteLater()
        if not accepted or not self._selection_current(ids, generation):
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Exportar reuniones", "reuniones.here.zip", _EXPORT_PACKAGE_FILTER
        )
        if path and self._selection_current(ids, generation):
            destination = Path(path)
            export = self._controller.export_meetings
            self._start_portable_job(
                "portable-export",
                "Preparando exportación…",
                lambda report, cancelled: export(
                    ids, destination, include_audio, report, cancelled
                ),
            )

    def _choose_markdown_export(self):
        if self._detail is None or self._historical or not self._can_transfer():
            return
        meeting_id = self._detail.meeting.id
        generation = self._detail_generation
        path, _ = QFileDialog.getSaveFileName(
            self, "Exportar Markdown", "reunión.md", _EXPORT_MARKDOWN_FILTER
        )
        if not path or generation != self._detail_generation:
            return
        destination = Path(path)
        export = self._controller.export_meeting_markdown
        self._start_portable_job(
            "portable-markdown",
            "Exportando Markdown…",
            lambda _report, cancelled: export(meeting_id, destination, cancelled),
        )

    def _choose_import(self):
        if not self._can_transfer():
            return
        path, _ = QFileDialog.getOpenFileName(self, "Importar paquete", "", _IMPORT_PACKAGE_FILTER)
        if path:
            source = Path(path)
            import_archive = self._controller.import_meetings
            self._start_portable_job(
                "portable-import",
                "Preparando importación…",
                lambda report, cancelled: import_archive(source, report, cancelled),
            )

    def _start_portable_job(
        self,
        kind: str,
        message: str,
        operation: Callable[
            [Callable[[int], None], Callable[[], bool]],
            ExportResult | ImportReport | MarkdownExportResult,
        ],
    ):
        if not self._can_transfer():
            return
        progress = _PortableProgress()
        request = self._jobs.submit(
            kind, lambda: operation(progress.report, progress.cancelled.is_set)
        )
        if request is None:
            return
        self._portable_job = (request, progress)
        self._portable_report.clear()
        self._portable_report.hide()
        self._portable_progress.setText(message)
        self._portable_cancel.setEnabled(True)
        self._portable_cancel.show()
        self._update_portable_actions()
        self._portable_timer.start()

    def _show_portable_progress(self):
        if self._portable_job is None:
            return
        _, progress = self._portable_job
        byte_count = progress.latest()
        cancelling = progress.cancelled.is_set()
        if byte_count is not None:
            text = f"{byte_count} bytes procesados"
            self._portable_progress.setText(f"Cancelando… {text}" if cancelling else text)
        elif cancelling:
            self._portable_progress.setText("Cancelando…")

    def _cancel_portable_job(self):
        if self._portable_job is not None:
            _, progress = self._portable_job
            progress.cancelled.set()
            self._portable_cancel.setEnabled(False)
            self._show_portable_progress()

    def _finish_portable_job(self, request, kind, value, error):
        if self._portable_job is None or self._closed or request != self._portable_job[0]:
            return
        self._portable_timer.stop()
        self._portable_job = None
        self._portable_cancel.hide()
        self._update_portable_actions()
        if error is not None:
            message = self._portable_error(kind, error)
        elif kind == "portable-markdown":
            message = "\n".join(("Exportación Markdown finalizada.", *value.warnings))
        elif isinstance(value, ExportResult):
            message = "\n".join((f"Exportación finalizada · {value.path}", *value.warnings))
        else:
            message = "Importación finalizada"
            answer_publication = getattr(value, "answer_publication", None)
            if answer_publication == "failed":
                message = (
                    "Falló la publicación de respuestas. Las reuniones importadas se conservaron."
                )
            elif answer_publication == "cancelled":
                message = (
                    "Se canceló la publicación de respuestas. "
                    "Las reuniones importadas se conservaron."
                )
            self._show_import_report(value)
        self._portable_progress.setText(message)

    @staticmethod
    def _portable_error(kind, error):
        if isinstance(error, PartialMarkdownExport):
            return (
                f"Se guardaron {error.published} de {error.total} archivos Markdown. "
                "Revisá la carpeta."
            )
        if isinstance(error, (ExportCancelled, ImportCancelled)):
            return "Transferencia cancelada."
        if isinstance(error, InsufficientSpace):
            if kind == "portable-markdown":
                return "No hay espacio suficiente para guardar el documento."
            return "No hay espacio suficiente para guardar el paquete."
        if isinstance(error, InvalidPackage):
            return "El paquete es inválido o no se pudo leer."
        if isinstance(error, UnsupportedSchema):
            return "La versión del paquete o del catálogo no es compatible."
        if isinstance(error, IntegrityFailure):
            return "Falló una comprobación de integridad."
        if kind == "portable-markdown":
            if isinstance(error, NotFound):
                return "No hay una transcripción disponible para exportar."
            if isinstance(error, Conflict):
                return "La reunión cambió. Volvé a intentar la exportación."
            return (
                "No se pudo exportar el documento Markdown.\n"
                "Elegí un destino fuera de la biblioteca y sin archivos del mismo nombre."
            )
        if isinstance(error, Conflict):
            return "La reunión cambió. Revisá la selección y volvé a intentar."
        if kind == "portable-export":
            return "No se pudo exportar la selección."
        return "No se pudo importar el paquete."

    def _show_import_report(self, report: ImportReport):
        rows: dict[str, str] = {}
        for meeting in report.meetings:
            status = _IMPORT_STATUS[meeting.status]
            reason = _IMPORT_REASON.get(meeting.reason, meeting.reason)
            summary = f"{meeting.meeting_id} · {status}"
            rows[meeting.meeting_id] = f"{summary} · {reason}" if reason else summary
        for identity in report.pending_recovery_ids:
            rows[identity] = f"{identity} · Confirmación pendiente de recuperación local"
        order = report.manifest_order or tuple(rows)
        self._portable_report.addItems([rows[identity] for identity in order if identity in rows])
        if report.cleanup_pending:
            self._portable_report.addItem(
                "Limpieza del área temporal pendiente de recuperación local"
            )
        self._portable_report.setVisible(
            bool(report.meetings or report.pending_recovery_ids or report.cleanup_pending)
        )
        if any(meeting.status == "inserted" for meeting in report.meetings):
            # A cancellation or local recovery warning can follow a durable commit.
            # Refresh the rows without reopening an unchanged detail or playback.
            if not self._deletion_jobs:
                self._debounce.stop()
                self._generation += 1
                self._load_participants()
                self._request_first(retain_selection=True)

    @staticmethod
    def _meeting_id(item: MeetingSummary | SearchHit) -> str:
        return item.meeting_id if isinstance(item, SearchHit) else item.meeting.id

    def _ask_selected(self) -> None:
        if self._closed or self._deletion_jobs or self._historical:
            return
        ids = (
            (self._detail.meeting.id,) if self._detail is not None else self._selected_meeting_ids()
        )
        if self._projects and not ids:
            try:
                ids = self._projects.ids(self._project_id)
            except (OSError, ValueError, RuntimeError) as error:
                self._project_notice(str(error))
                return
            if not ids:
                self._project_notice("El proyecto no tiene reuniones.")
                return
        self.ask_requested.emit(ids)

    def _extract_detail(self) -> None:
        if (
            not self._closed
            and not self._deletion_jobs
            and self._detail is not None
            and not self._historical
        ):
            self.extraction_requested.emit(self._detail.meeting.id)

    def _open_row(self, row, _column=0):
        if 0 <= row < len(self._items):
            item = self._items[row]
            identity = self._meeting_id(item)
            self.meeting_selected.emit(identity)
            if isinstance(item, SearchHit):
                self.open_target(Citation(item.meeting_id, item.revision_id, item.segment_id))
            else:
                self._open_detail(identity)

    def set_application_state(self, state: ApplicationState) -> None:
        self._update_delete_button()
        self._playback.set_application_state(state)
        if self._clips:
            self._clips.set_application_state(state)

    def open_target(self, target: CitationTarget | Citation) -> None:
        """Open evidence by identity and resolve its authoritative metadata on a worker."""
        if self._closed or self._deletion_jobs:
            return
        citation = (
            target
            if isinstance(target, Citation)
            else Citation(target.meeting_id, target.revision_id, target.segment_id)
        )
        if self._detail is not None and self._detail.meeting.id == citation.meeting_id:
            self._reset_target()
        else:
            self._open_detail(citation.meeting_id)
        self._submit(
            "library-citation",
            lambda: self._controller.resolve_citation(citation),
            self._citation_generation,
        )

    def _open_detail(self, identity):
        if self._closed or self._deletion_jobs:
            return
        self.close_detail()
        self._detail_panel.show()
        self._layout_reader()
        self._detail_message.setText("Cargando detalle…")
        self._title.setEnabled(False)
        self._save.setEnabled(False)
        store, controller = self._projects, self._controller
        # Each read captures its own slot. Closing or replacing the detail
        # detaches it, so a late worker can never write into the next read.
        metadata: Future[dict] = Future()
        self._detail_attributes = metadata

        def read():
            detail = controller.get_meeting(identity)
            if detail is not None and store is not None and metadata.set_running_or_notify_cancel():
                metadata.set_result(store.get(identity))
            return detail

        self._submit("library-detail", read, self._detail_generation)

    def _refresh_halo(self):
        if self._detail and self._projects:
            identity = self._detail.meeting.id
            try:
                attributes = self._projects.get(identity)
            except (OSError, ValueError, RuntimeError):
                self._render_halo({})
                self._halo_toggle.hide()
                return
            self._render_halo(attributes)

    def _render_halo(self, attributes: dict) -> None:
        self._halo_toggle.setChecked(False)
        self._halo_list.clear()
        items = (
            []
            if is_private(attributes)
            else clean_halo_contributions(attributes.get("halo_contributions"))
        )
        self._halo_toggle.setText(f"Aportaciones de Halo ({len(items)})")
        self._halo_toggle.setVisible(self._projects is not None)
        if not items:
            empty = QListWidgetItem("No hubo aportaciones de Halo en esta reunión.")
            empty.setFlags(Qt.ItemFlag.NoItemFlags)
            self._halo_list.addItem(empty)
        for card in sorted(items, key=lambda item: item["offset_seconds"]):
            offset = card["offset_seconds"]
            minutes, seconds = divmod(int(offset), 60)
            key = card["category"]
            category = _HALO_CATEGORIES.get(key, key.replace("_", " ").capitalize())
            lines = [f"{minutes:02}:{seconds:02} · {category} · {card['title']}"]
            if trigger := card.get("trigger"):
                lines.append(f"Reconoció: «{trigger}»")
            lines.append(card["body"])
            if url := card.get("url"):
                lines.append(urlsplit(url).netloc)
            row = QListWidgetItem("\n".join(filter(None, lines)))
            row.setData(Qt.ItemDataRole.UserRole, offset)
            self._halo_list.addItem(row)

    def _seek_halo(self, item: QListWidgetItem) -> None:
        offset = item.data(Qt.ItemDataRole.UserRole)
        if self._clips and self._clips.wave.source and offset is not None:
            self._clips._seek(offset)

    def _render_detail(self, detail):
        self._detail = detail
        self._title.setText(detail.meeting.title)
        self._title.setCursorPosition(0)
        self._metadata.setText(
            _date(detail.meeting.started_at) + "    ·    " + _duration(detail.meeting.duration_ms)
        )
        self._title.setEnabled(True)
        self._save.setEnabled(True)
        messages = [self._detail_notice] if self._detail_notice else []
        messages.extend(str(warning) for warning in detail.warnings)
        self._detail_message.setText("\n".join(messages))
        names = {participant.id: participant.display_name for participant in detail.participants}
        if self._projects:
            aliases = self._attributes.get(detail.meeting.id, {}).get("aliases", {})
            names = {key: aliases.get(key, name) for key, name in names.items()}
        self._participants.setText("  ·  ".join(names.values()))
        self._participants.setVisible(bool(names))
        self._speaker_names = {
            (assignment.revision_id, assignment.speaker_key): names[assignment.participant_id]
            for assignment in detail.speaker_assignments
            if assignment.meeting_id == detail.meeting.id and assignment.participant_id in names
        }
        self._render_halo(self._attributes.get(detail.meeting.id, {}))
        self._render_transcript(detail)
        # Avoid competing with the pending citation's zero-timeout root handoff.
        if "library-citation" not in self._pending_reads:
            self._open_player(detail)

    def _open_player(self, detail):
        if self._projects and self._clips and detail.audio_assets and not self._historical:
            self._clips.open_meeting(self._projects.root, detail.meeting.id, self._projects)

    def _render_transcript(self, detail: MeetingDetail) -> None:
        self._revision.blockSignals(True)
        self._revision.clear()
        active = detail.meeting.active_revision_id
        for revision in detail.revisions:
            label = "Actual" if revision.id == active else "Histórica"
            self._revision.addItem(f"{label} · {revision.revision_number}", revision.id)
        index = self._revision.findData(active)
        if index >= 0:
            self._revision.setCurrentIndex(index)
        self._revision.blockSignals(False)
        self._revision.setVisible(self._revision.count() > 1)
        self._show_revision()

    def _revision_changed(self) -> None:
        self._reset_target()
        self._show_revision()
        if self._clips and self._detail:
            if self._historical:
                self._clips.clear()
            else:
                self._open_player(self._detail)

    def _set_historical(self, historical: bool) -> None:
        self._historical = historical
        active = self._detail is not None and self._detail.meeting.active_revision_id is not None
        self._current_revision.setVisible(historical and active)
        if historical:
            note = "Revisión histórica. Las acciones de reunión requieren la versión actual."
            self._revision_badge.setText(note)
        else:
            self._revision_badge.clear()
        self._update_portable_actions()

    def _show_revision(self) -> None:
        detail = self._detail
        if detail is None:
            return
        self._reset_copy()
        self._transcript.clear()
        revision_id = self._revision.currentData()
        revision = next((rev for rev in detail.revisions if rev.id == revision_id), None)
        partial = revision is not None and revision.status == "partial"
        heading = "Transcripción parcial" if partial else "Transcripción"
        self._transcript_heading.setText(heading)
        self._set_historical(
            revision is not None and revision_id != detail.meeting.active_revision_id
        )
        segments = [s for s in detail.segments if not revision_id or s.revision_id == revision_id]
        scopes = {_speaker_parts(s.speaker_key)[0] for s in segments}
        multi_chunk = sum(scope.startswith("chunk:") for scope in scopes) > 1
        for segment in segments:
            speaker = self._speaker_names.get(
                (segment.revision_id, segment.speaker_key or "")
            ) or _fallback_speaker_label(segment.speaker_key, multi_chunk=multi_chunk)
            timing = _timing(segment)
            clock = _duration(segment.start_ms) if segment.start_ms is not None else ""
            if segment.end_ms is not None and not clock:
                clock = "Fin " + _duration(segment.end_ms)
            item = QListWidgetItem(
                " · ".join(filter(None, (speaker, timing))) + "\n" + segment.text
            )
            item.setData(Qt.ItemDataRole.UserRole, segment)
            item.setData(ROW_ROLE, Passage(segment.text, speaker, clock))
            item.setToolTip(escape(timing))
            self._transcript.addItem(item)
        if not self._transcript.count() and revision is not None and revision.raw_text:
            item = QListWidgetItem(revision.raw_text)
            item.setData(ROW_ROLE, Passage(revision.raw_text, "", ""))
            self._transcript.addItem(item)
        if not self._transcript.count():
            self._transcript_heading.setText("Sin transcripción disponible")
        self._copy.setVisible(bool(self._transcript.count()))
        self._transcript.scrollToTop()

    def _reset_copy(self) -> None:
        self._copy_timer.stop()
        self._copy.setText("Copiar")

    def _copy_transcript(self) -> None:
        if not self._detail or not self._transcript.count():
            return
        if self._projects:
            try:
                if is_private(self._projects.get(self._detail.meeting.id)):
                    self._project_notice("Hay fragmentos privados. Copiá un recorte público.")
                    return
            except (OSError, ValueError, RuntimeError) as error:
                self._project_notice(str(error))
                return
        lines = []
        for index in range(self._transcript.count()):
            row = self._transcript.item(index).data(ROW_ROLE)
            lines.append(f"{row.speaker} · {row.text}" if row.speaker else row.text)
        QApplication.clipboard().setText("\n\n".join(lines))
        self._copy.setText("Copiado")
        self._copy_timer.start(1600)

    def _reject_citation(self, error: RootAdmissionError) -> None:
        self.close_detail()
        self._message.setText(str(error))

    def _render_target(self, target: CitationTarget) -> None:
        # The queued Qt delivery is later than the guarded citation lookup.
        # Check the active library again before showing evidence or opening a WAV.
        with ExitStack() as scope:
            if isinstance(self._controller, ApplicationUiAdapter):
                try:
                    scope.enter_context(self._controller._root_work(gate_timeout=0))
                except RootAdmissionError as error:
                    self._reject_citation(error)
                    return
            self._present_target(target, scope)

    def _present_target(self, target: CitationTarget, scope: ExitStack) -> None:
        detail = self._detail
        if detail is None or detail.meeting.id != target.meeting_id:
            return
        revision_index = self._revision.findData(target.revision_id)
        revision_available = revision_index >= 0
        if revision_available and self._revision.currentIndex() != revision_index:
            self._revision.blockSignals(True)
            self._revision.setCurrentIndex(revision_index)
            self._revision.blockSignals(False)
            self._show_revision()
        selected = None
        for index in range(self._transcript.count()):
            item = self._transcript.item(index)
            segment = item.data(Qt.ItemDataRole.UserRole)
            if (
                segment is not None
                and segment.id == target.segment_id
                and segment.revision_id == target.revision_id
            ):
                selected = item
                break
        if selected is None and target.status != "missing":
            self._citation_message.setText("Volvé a abrir la reunión para ver este segmento.")
            self._citation_message.show()
            return

        active_revision = detail.meeting.active_revision_id
        if target.status == "historical" or (
            target.status == "missing"
            and selected is not None
            and target.revision_id != active_revision
        ):
            self._set_historical(True)
        if selected is not None:
            self._transcript.setCurrentItem(selected)
            self._transcript.scrollToItem(selected, QAbstractItemView.ScrollHint.PositionAtCenter)
        if self._clips:
            if (
                target.status == "current"
                and target.revision_id == active_revision
                and target.audio_path is not None
                and detail.audio_assets
            ):
                if (
                    target.timing_source == "absent"
                    or target.start_ms is None
                    or target.start_ms < 0
                ):
                    # A new manual player opens after the citation's root lease closes.
                    self._clips.clear_cue()
                    self._citation_message.setText(
                        "Sin marca de tiempo. Podés recorrer el audio manualmente."
                    )
                    self._citation_message.show()
                    return
                if self._clips.isHidden():
                    self._open_player(detail)
                self._clips.cue_citation(target, scope)
                return
            # Never expose the active revision's WAV alongside historical evidence.
            self._clips.clear()
        self._playback.show()
        self._playback.load(target, revision_available=revision_available, source_scope=scope)

    def _open_current_revision(self) -> None:
        detail = self._detail
        if detail is None or detail.meeting.active_revision_id is None:
            return
        revision_id = detail.meeting.active_revision_id
        segment = next((item for item in detail.segments if item.revision_id == revision_id), None)
        if segment is None:
            self._revision.setCurrentIndex(self._revision.findData(revision_id))
        else:
            self.open_target(Citation(detail.meeting.id, revision_id, segment.id))

    def _select_segment(self, item):
        if self._detail is None:
            return
        segment = item.data(Qt.ItemDataRole.UserRole)
        if segment is None:
            return
        meeting = self._detail.meeting
        target = CitationTarget(
            meeting_id=meeting.id,
            revision_id=segment.revision_id,
            segment_id=segment.id,
            title=meeting.title,
            started_at=meeting.started_at,
            text=segment.text,
            speaker=self._speaker_names.get((segment.revision_id, segment.speaker_key)),
            start_ms=segment.start_ms,
            end_ms=segment.end_ms,
            timing_source=segment.timing_source,
            status="current" if segment.revision_id == meeting.active_revision_id else "historical",
        )
        self.segment_selected.emit(target)
        self.open_target(target)

    def _save_title(self):
        if self._detail is None or self._closed:
            return
        meeting = self._detail.meeting
        patch = MeetingPatch(title=self._title.text())

        def save():
            updated = self._controller.update_meeting(meeting.id, patch, meeting.row_version)
            if self._projects:
                self._projects.update(meeting.id, manual_title=True)
            return updated

        self._save.setEnabled(False)
        self._submit(
            "library-title",
            save,
            self._detail_generation,
        )

    def close_detail(self):
        self._clear_detail()

    def _discard_detail_attributes(self) -> None:
        if self._detail_attributes is not None:
            # A deletion can invalidate the meeting while get_meeting is in flight.
            # Skip an unstarted lookup and detach any already running one.
            self._detail_attributes.cancel()
            self._detail_attributes = None

    def _clear_detail(self, *, release_playback: bool = True) -> None:
        self._detail_generation += 1
        self._discard_detail_attributes()
        if self._delete_dialog is not None:
            self._delete_dialog.reject()
        self._requests.pop("library-delete-preview", None)
        for kind in _DETAIL_READS:
            self._pending_reads.pop(kind, None)
            self._requests.pop(kind, None)
        if self._clips and release_playback:
            self._clips.clear()
        self._reset_target(release_playback=release_playback)
        self._detail = None
        self._set_historical(False)
        self._detail_notice = ""
        self._speaker_names.clear()
        self._halo_toggle.setChecked(False)
        self._halo_toggle.hide()
        self._halo_list.clear()
        self._participants.clear()
        self._participants.hide()
        self._metadata.clear()
        self._revision.hide()
        self._transcript_heading.clear()
        self._copy.hide()
        self._reset_copy()
        self._transcript.clear()
        self._title.clear()
        self._detail_panel.hide()
        self._layout_reader()

    def _reset_target(self, *, release_playback: bool = True) -> None:
        self._citation_generation += 1
        self._citation_message.clear()
        self._citation_message.hide()
        if release_playback:
            self._playback.clear()
        self._playback.hide()

    def invalidate_catalog(self):
        """Refresh accepted catalog changes; no deletion authority is inferred here."""
        if self._started and not self._closed:
            self._load_participants()
            self.refresh()

    def _pause_for_delete(self, request: int, meeting_id: str) -> None:
        self.assistantContextRevoked.emit()
        if self._closed:
            raise RuntimeError("Library view is closed")
        self._deletion_jobs.add(request)
        self._update_portable_actions()
        self._debounce.stop()
        self._generation += 1
        self._participant_generation += 1
        self._pending_reads.clear()
        self._requests.clear()
        self._discard_detail_attributes()
        media_meeting = self._playback.meeting_id
        if media_meeting is None and self._clips:
            media_meeting = self._clips.player.meeting_id
        if media_meeting is not None and media_meeting != meeting_id:
            if self._detail is None or self._detail.meeting.id != media_meeting:
                self._clear_detail(release_playback=False)
            else:
                self._detail_generation += 1
                self._save.setEnabled(True)
        else:
            self.close_detail()
        self._cursor = None
        self._attributes.clear()
        self._items.clear()
        self._results.setRowCount(0)
        self._loading = False
        self._message.clear()
        self._warning.clear()
        self._participant_warning.clear()
        self._participant_retry.hide()
        self._record.hide()
        self._clear.hide()
        self._retry.hide()
        self._more.hide()

    @property
    def playback_settled(self) -> bool:
        return self._playback.source_settled and (not self._clips or self._clips.source_settled)

    def shutdown(self):
        if self._closed:
            return
        self._closed = True
        self._cancel_portable_job()
        self._portable_timer.stop()
        self._portable_job = None
        self._closing.emit()
        self._deletion_jobs.clear()
        self._pending_reads.clear()
        self._generation += 1
        self._debounce.stop()
        self._clear_detail(release_playback=False)
        if self._clips:
            self._clips.shutdown()
        self._playback.shutdown()
