"""Read-only, local activity viewer for the development profile."""

from collections.abc import Callable
from datetime import datetime

from here.config.paths import get_data_dir
from here.intelligence.assistant_remote import _private_summary_input
from here.intelligence.assistant_types import CATEGORIES
from here.logging_setup import recent_halo_events
from here.ui.assistant_dialog import NAMES
from here.ui.theme import desktop_theme
from PySide6.QtCore import QMetaObject, QObject, Qt, QThreadPool, QTimer, QUrl, Signal, Slot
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
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

_EVENTS = {
    "pipeline_timing": "Tiempos del flujo",
    "memory_consolidated": "Memoria consolidada",
    "semantic_evaluated": "Evaluación de IA",
    "semantic_silent": "IA en silencio",
    "semantic_routed": "Acción de IA",
    "cache_hit": "Respuesta en caché",
    "budget_notice": "Aviso de cupo",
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
    "realtime_turn_failed": "Error al transcribir un turno",
    "realtime_reconnecting": "Reconectando el audio",
    "realtime_connecting": "Conectando con audio",
    "realtime_ready": "Conexión lista",
    "realtime_failed": "Falló el modo en vivo",
    "realtime_fallback": "Transcripción al detener",
}
_REASONS = {
    "helpful": "Respuesta útil",
    "not_helpful": "Sin aporte útil",
    "rhetorical": "Pregunta retórica",
    "chatter": "Charla informal",
    "already_answered": "Ya respondida",
    "private_info": "Información privada",
    "needs_web": "Requiere la web",
    "routed_web": "Búsqueda web",
    "routed_local": "Consulta local",
    "direct_answer": "Respuesta directa",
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
    ai="IA",
    web="Web",
    audio_only="Solo grabar",
    deferred="Al finalizar",
    local="Local",
    realtime="Tiempo real",
    live="Por intervalos",
)


def format_ms(value: float | None) -> str:
    if value is None:
        return "—"
    if value < 1000:
        return f"{value:.0f} ms"
    return f"{value / 1000:.2f} s".replace(".", ",")


def timing_breakdown(values: dict) -> str:
    stages = (
        ("stt_ms", "STT"),
        ("wait_ms", "Espera"),
        ("local_ms", "Local"),
        ("semantic_ms", "IA"),
        ("web_ms", "Web"),
        ("compact_ms", "Compact"),
        ("ui_ms", "UI"),
    )
    return " · ".join(
        f"{label} {format_ms(values[key])}" for key, label in stages if values.get(key) is not None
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
    if event["event"] == "pipeline_timing":
        return (
            time,
            _SUBJECTS.get(event.get("category") or event.get("mode", ""), "Halo"),
            _EVENTS["pipeline_timing"],
            timing_breakdown(event),
            format_ms(event.get("total_ms")),
        )
    return (
        time,
        _SUBJECTS.get(event.get("category") or event.get("mode", ""), "Halo"),
        "Con fuentes" if event.get("reason") == "sources_only" else _EVENTS[event["event"]],
        detail,
        f"{elapsed:.2f} s" if elapsed is not None else "—",
    )


class HaloLogDialog(QDialog):
    ready = Signal(object)

    def __init__(self, parent: QWidget, telemetry_provider: Callable[[], dict] | None = None):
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
        self.kpis = QLabel()
        self.kpis.setWordWrap(True)
        self.kpis.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.kpis)
        tabs = QTabWidget()
        layout.addWidget(tabs)
        disk, session, pipeline = QWidget(), QWidget(), QWidget()
        tabs.addTab(disk, "Eventos (disco)")
        tabs.addTab(session, "Sesión actual (memoria)")
        tabs.addTab(pipeline, "Tiempos (pipeline)")
        pipeline_layout = QVBoxLayout(pipeline)
        disk_layout = QVBoxLayout(disk)
        session_layout = QVBoxLayout(session)
        self.theme = desktop_theme()
        self.summary = QLabel("Buscando eventos…")
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        disk_layout.addWidget(self.summary)
        self.table = self._table("Eventos recientes de Halo", "Tema", "Evento")
        disk_layout.addWidget(self.table)
        hint = QLabel(
            "Hasta 80 eventos recientes · Actualización cada 2 s · Sin audio ni transcripciones"
        )
        hint.setProperty("role", "note")
        hint.setWordWrap(True)
        disk_layout.addWidget(hint)
        self.trace_table = self._table("Sesión actual de Halo", "Fragmento", "Decisión")
        self.trace_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        session_layout.addWidget(self.trace_table)
        self.timings_table = self._table(
            "Tiempos de Halo", "Fragmento", "Camino", "Etapas", "Total"
        )
        self.timings_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        self.timings_table.setColumnWidth(1, 155)
        total_header = self.timings_table.horizontalHeaderItem(4)
        if total_header:
            total_header.setToolTip("Total Halo sin el tramo previo de STT")
        pipeline_layout.addWidget(self.timings_table)
        pipeline_layout.addWidget(
            QLabel("El total de Halo se mide desde la confirmación, sin STT.")
        )
        for page in (session_layout, pipeline_layout):
            note = QLabel("Solo en memoria de esta sesión · nunca se guarda en disco")
            note.setProperty("role", "note")
            page.addWidget(note)
        self._reset_connection: QMetaObject.Connection | None = None
        self.set_telemetry_provider(telemetry_provider)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.ready.connect(self.render_events, Qt.ConnectionType.QueuedConnection)

    def _table(
        self, name: str, subject: str, action: str, detail: str = "Detalle", total: str = "Duración"
    ) -> QTableWidget:
        table = QTableWidget(0, 5)
        table.setHorizontalHeaderLabels(["Hora", subject, action, detail, total])
        table.verticalHeader().hide()
        table.setShowGrid(False)
        table.setStyleSheet(f"QTableWidget {{ alternate-background-color: {self.theme.canvas}; }}")
        table.setAlternatingRowColors(True)
        table.setAccessibleName(name)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        return table

    def set_telemetry_provider(self, provider: Callable[[], dict] | None) -> None:
        if self._reset_connection is not None:
            QObject.disconnect(self._reset_connection)
            self._reset_connection = None
        self._provider = provider
        reset = getattr(getattr(provider, "__self__", None), "telemetryReset", None)
        if reset is not None:
            self._reset_connection = reset.connect(self._clear_session)
        self.kpis.setVisible(provider is not None)
        self._clear_session()

    @Slot()
    def _clear_session(self) -> None:
        self.kpis.clear()
        self.trace_table.setRowCount(0)
        self.timings_table.setRowCount(0)

    def _refresh_session(self, data: dict) -> None:
        counters = (
            ("Frases", "phrases_received"),
            ("Local", "local_hits"),
            ("Eval. IA", "semantic_calls"),
            ("Web", "web_calls"),
            ("Caché", "cache_hits"),
            ("Mostradas", "cards_shown"),
            ("Silencio IA", "semantic_silent"),
            ("Bloqueadas", "budget_blocked"),
            ("Errores", "errors"),
        )
        counts = " · ".join(f"{label} {data.get(key, 0)}" for label, key in counters)
        tokens = data.get("input_tokens", 0) + data.get("output_tokens", 0)
        self.kpis.setText(
            f"{counts}\nCupo {data.get('requests_used', 0)}/{data.get('requests_limit', 0)}"
            f" · Latencia media {data.get('avg_latency_ms', 0):.0f} ms"
            f" · Tokens {tokens} · ~US${data.get('estimated_cost_usd', 0):.6f} (solo tokens)"
            f"\nPromedios · Local {format_ms(data.get('avg_local_ms'))}"
            f" · Directo IA {format_ms(data.get('avg_direct_ai_ms'))}"
            f" · Web {format_ms(data.get('avg_web_ms'))} · STT {format_ms(data.get('avg_stt_ms'))}"
        )
        for table, entries, columns in (
            (self.trace_table, data.get("trace", []), ("decision", "detail", "duration")),
            (self.timings_table, data.get("timings", []), ("path", "breakdown", "total")),
        ):
            table.setRowCount(len(entries))
            for i, entry in enumerate(entries):
                for j, key in enumerate(("time", "excerpt", *columns)):
                    value = entry.get(key, "")
                    if key == "excerpt" and _private_summary_input(value):
                        value = "[privado]"
                    cell = QTableWidgetItem(value)
                    if table is self.timings_table:
                        cell.setToolTip(value)
                    table.setItem(i, j, cell)
        self.timings_table.resizeRowsToContents()

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh()
        self.timer.start(2000)

    def hideEvent(self, event):
        self.timer.stop()
        self.trace_table.setRowCount(0)
        self.timings_table.setRowCount(0)
        super().hideEvent(event)

    @Slot()
    def refresh(self):
        if self._provider is not None:
            self._refresh_session(self._provider())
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
