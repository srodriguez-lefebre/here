"""Read-only, local activity viewer for the development profile."""

from datetime import datetime

from here.config.paths import get_data_dir
from here.intelligence.assistant_types import CATEGORIES
from here.logging_setup import recent_halo_events
from here.ui.assistant_dialog import NAMES
from here.ui.theme import desktop_theme
from PySide6.QtCore import Qt, QThreadPool, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

_EVENTS = {
    "session_start": "Inicio",
    "assistance_changed": "Preferencias",
    "first_partial": "Texto provisional",
    "first_confirmed": "Texto confirmado",
    "no_match": "Sin sugerencia",
    "card_suppressed": "Omitida",
    "card_fallback": "Sin verificar",
    "card_shown": "Tarjeta visible",
    "card_queued": "En espera",
    "worker_error": "Error interno",
    "muted": "Silenciado",
    "lookup_started": "Consultando",
    "lookup_completed": "Verificada",
    "lookup_failed": "Falló la consulta",
    "realtime_connecting": "Conectando con audio",
    "realtime_ready": "Conexión lista",
    "realtime_failed": "Falló el modo en vivo",
    "realtime_fallback": "Transcripción al detener",
}
_REASONS = {
    "not_live": "Elegí Tiempo real o Por intervalos",
    "disabled": "Asistencia desactivada",
    "active": "Asistencia activa",
    "card_limit": "Límite de tarjetas por hora",
    "permission_denied": "Consulta desactivada",
    "request_limit": "Límite de consultas por hora",
    "missing_city": "Falta la ciudad",
    "invalid_query": "Consulta no válida",
    "sensitive_query": "Filtro de privacidad",
    "missing_credential": "Falta la clave de OpenAI",
    "cancelled": "Cancelada",
    "timeout": "Tiempo de espera agotado",
    "connection_error": "Sin conexión con el proveedor",
    "queue_overflow": "Se llenó la cola de audio en vivo",
    "audio_incomplete": "Llegó audio incompleto a la transcripción",
    "api_error": "Error del proveedor",
    "incomplete_response": "Respuesta incompleta",
    "invalid_response": "Formato inesperado",
    "unsupported_content": "Contenido no compatible con la tarjeta",
    "multiple_messages": "La consulta devolvió varios mensajes",
    "answer_too_long": "Respuesta demasiado larga",
    "insufficient_answer": "Información insuficiente",
    "search_incomplete": "Búsqueda incompleta",
    "sources_rejected": "Fuentes no válidas",
    "sources_only": "Páginas consultadas sin cita directa",
    "citation_rejected": "Cita ausente o inválida",
    "citation_missing": "La respuesta llegó sin cita",
    "citation_type": "Tipo de cita no compatible",
    "citation_url": "Enlace de la cita no válido",
    "citation_bounds": "La cita apunta fuera del texto",
    "weather_feed_only": "Pronóstico sin página web verificable",
    "multiple_citations": "Citas de distintas URL",
    "answer_rejected": "Respuesta no válida",
    "category_disabled": "Tema desactivado",
    "skipped": "Marcada para no repetir",
    "duplicate": "Repetida",
    "cooldown": "Pausa entre avisos",
    "busy": "Otras consultas en curso",
    "worker_error": "Error interno",
    "no_result": "Sin respuesta válida",
    "detector": "Análisis local",
    "context": "Carga del proyecto",
}
_SUBJECTS = dict(zip(CATEGORIES, NAMES, strict=True))
_SUBJECTS.update(
    audio_only="Solo grabar",
    deferred="Al finalizar",
    local="Local",
    realtime="Tiempo real",
    live="Por intervalos",
)


def _row(event: dict) -> tuple[str, ...]:
    try:
        time = datetime.fromisoformat(event["time_utc"]).astimezone().strftime("%H:%M:%S")
    except (ValueError, OverflowError, OSError):
        time = "—"
    detail = _REASONS.get(event.get("reason", ""), "")
    if status := event.get("http_status"):
        detail = f"HTTP {status}  ·  {detail}" if detail else f"HTTP {status}"
    elapsed = event.get("elapsed_seconds")
    return (
        time,
        _SUBJECTS.get(event.get("category") or event.get("mode", ""), "Halo"),
        "Con fuentes" if event.get("reason") == "sources_only" else _EVENTS[event["event"]],
        detail,
        f"{elapsed:.2f} s" if elapsed is not None else "—",
    )


class HaloLogDialog(QDialog):
    ready = Signal(object)

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setWindowTitle("Here Dev · Diagnóstico de Halo")
        self.resize(810, 460)
        self.setMinimumWidth(685)
        self.root = get_data_dir()
        self.reading = False
        self.previous = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 18)
        top = QHBoxLayout()
        title = QLabel("Actividad de Halo")
        title.setProperty("role", "heading")
        top.addWidget(title)
        top.addStretch()
        open_folder = QPushButton("Abrir carpeta")
        open_folder.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.root / "logs")))
        )
        top.addWidget(open_folder)
        layout.addLayout(top)
        self.summary = QLabel("Buscando eventos…")
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.summary)
        table = self.table = QTableWidget(0, 5)
        table.setHorizontalHeaderLabels(["Hora", "Tema", "Evento", "Detalle", "Duración"])
        table.verticalHeader().hide()
        table.setShowGrid(False)
        self.theme = desktop_theme()
        table.setStyleSheet(f"QTableWidget {{ alternate-background-color: {self.theme.canvas}; }}")
        table.setAlternatingRowColors(True)
        table.setAccessibleName("Eventos recientes de Halo")
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(table)
        hint = QLabel(
            "Hasta 80 eventos recientes · Actualización cada 2 s · Sin audio ni transcripciones"
        )
        hint.setProperty("role", "note")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.ready.connect(self.render_events, Qt.ConnectionType.QueuedConnection)

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh()
        self.timer.start(2000)

    def hideEvent(self, event):
        self.timer.stop()
        super().hideEvent(event)

    @Slot()
    def refresh(self):
        if self.reading:
            return
        self.reading = True
        root = self.root

        def read():
            events = recent_halo_events(root)
            try:
                self.ready.emit(events)
            except RuntimeError:
                pass  # The user closed the desktop during the read.

        QThreadPool.globalInstance().start(read)

    @Slot(object)
    def render_events(self, events):
        self.reading = False
        if events == self.previous:
            return
        self.previous = events
        rows = [_row(e) for e in events]
        if not rows:
            text = "Iniciá una grabación para ver qué recibe Halo y cuándo responde."
        else:
            index = next(
                (
                    i
                    for i, e in enumerate(events)
                    if e["event"] in {"lookup_failed", "realtime_failed", "worker_error"}
                ),
                None,
            )
            if index is None:
                text = "Más recientes primero. Duración de la conexión o consulta."
            else:
                time, subject, event, detail, _ = rows[index]
                text = "  ·  ".join(filter(None, ("Último fallo", time, subject, detail or event)))
        self.summary.setText(text)
        self.table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                cell = QTableWidgetItem(value)
                cell.setToolTip(value)
                if j == 2 and events[i]["level"] == "WARNING":
                    cell.setForeground(QColor(self.theme.danger))
                self.table.setItem(i, j, cell)
