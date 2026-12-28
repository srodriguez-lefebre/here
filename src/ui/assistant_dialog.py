"""Project preferences and transient intervention history."""

from collections.abc import Callable
from dataclasses import replace
from textwrap import fill

from here.intelligence.assistant_types import (
    CATEGORIES,
    MAX_HOURLY_CARDS,
    MAX_HOURLY_REQUESTS,
    READING_SECONDS,
    Card,
    Preferences,
)
from here.ui.assistant_card import label
from here.ui.theme import ChoiceBox, desktop_theme, stylesheet
from PySide6.QtCore import QPointF, QSignalBlocker, Qt, QTimer
from PySide6.QtGui import QPainter, QPen, QWheelEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QStyle,
    QStyleOptionButton,
    QTabWidget,
    QToolButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

NAMES = (
    "Cálculos",
    "Fechas",
    "Conversiones",
    "Pendientes",
    "Decisiones",
    "Preguntas",
    "Sugerencias",
    "Precios",
    "Clima",
    "Lugares",
    "Conceptos",
    "Tipo de cambio",
    "Búsquedas",
)


_LEVEL_HINTS = (
    "Solo pedidos directos y dudas concretas · pausa de 2 min entre avisos.",
    "Dudas reales, definiciones y datos útiles · pausa de 45 s entre avisos.",
    "Acompaña con más frecuencia (agrupa cada 7 s) · sin pausa fija entre avisos.",
)
_REQUESTS = {
    0: "Sin red",
    30: "Mínimo",
    120: "Equilibrado",
    360: "Alto",
    MAX_HOURLY_REQUESTS: "Libre",
}
_AI = frozenset(("questions", "suggestions"))
_LOCAL = {
    "Cálculos y conversiones": ("calculation", "conversion"),
    "Fechas y hora": ("dates",),
    "Pendientes y decisiones": ("tasks", "decisions"),
    "Precios": ("prices",),
}
_WEB = {
    "Búsquedas y conceptos": ("search", "concepts"),
    "Clima": ("weather",),
    "Tipo de cambio": ("exchange",),
    "Lugares": ("places",),
}


def detail(card: Card) -> str:
    parts = [card.body]
    for prefix, value in (("Origen", card.origin), ("Consulta", card.query), ("Cita", card.quote)):
        if value and value not in card.body:
            parts.append(f"{prefix} · {value}")
    if card.url:
        parts.append(card.url)
    return "\n\n".join(parts)


class _Checkbox(QCheckBox):
    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        if not self.isChecked():
            return
        option = QStyleOptionButton()
        self.initStyleOption(option)
        rect = self.style().subElementRect(QStyle.SubElement.SE_CheckBoxIndicator, option, self)
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.translate(QPointF(rect.center()) + QPointF(0.5, 0.5))
            pen = QPen(Qt.GlobalColor.white, 1.9)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            if self.checkState() == Qt.CheckState.PartiallyChecked:
                painter.drawLine(QPointF(-4, 0), QPointF(4, 0))
            else:
                painter.drawPolyline([QPointF(-4, 0), QPointF(-1, 3), QPointF(4, -3)])


def _wrap_tooltip(text: str, width: int = 43) -> str:
    return "\n".join(fill(line, width=width) for line in text.splitlines())


def _with_help(caption: QLabel | QCheckBox, tip: str) -> QHBoxLayout:
    wrapped = _wrap_tooltip(tip)
    control = caption.buddy() if isinstance(caption, QLabel) else caption
    if control is not None:
        control.setAccessibleDescription(tip)
        control.setToolTip(wrapped)
    badge = QToolButton()
    badge.setProperty("role", "helpBadge")
    badge.setText("?")
    badge.setFixedSize(22, 22)
    badge.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    badge.setAccessibleName(f"Ayuda sobre {caption.text()}")
    badge.setAccessibleDescription(tip)
    badge.setToolTip(wrapped)
    badge.clicked.connect(
        lambda: QToolTip.showText(badge.mapToGlobal(badge.rect().bottomLeft()), wrapped, badge)
    )
    row = QHBoxLayout()
    row.setSpacing(6)
    row.addWidget(caption)
    row.addWidget(badge)
    row.addStretch()
    return row


class _PreferenceChoice(ChoiceBox):
    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        # Scrolling the page must never change a setting such as "Sin red".
        event.ignore()


class _Form(QGridLayout):
    def field(
        self, title: str, control: QWidget, tip: str, layout: QHBoxLayout | None = None
    ) -> None:
        caption = QLabel(title)
        caption.setBuddy(control)
        control.setAccessibleName(title)
        row = self.rowCount()
        self.addLayout(_with_help(caption, tip), row, 0)
        if layout is None:
            self.addWidget(control, row, 1)
        else:
            self.addLayout(layout, row, 1)

    def option(self, box: QCheckBox, tip: str) -> None:
        self.addLayout(_with_help(box, tip), self.rowCount(), 0, 1, 2)

    def full(self, widget: QWidget) -> None:
        self.addWidget(widget, self.rowCount(), 0, 1, 2)


class _Topic(_Checkbox):
    """Keep a legacy subset until the user explicitly edits this pair."""

    def __init__(self, title: str, keys: tuple[str, ...], selected: tuple[str, ...]):
        super().__init__(title)
        self.keys = keys
        self.previous = set(keys).intersection(selected)
        if self.previous and len(self.previous) < len(keys):
            self.setCheckState(Qt.CheckState.PartiallyChecked)
        else:
            self.setChecked(bool(self.previous))

    def nextCheckState(self) -> None:  # noqa: N802
        self.setChecked(self.checkState() != Qt.CheckState.Checked)

    def selected(self) -> set[str]:
        if self.checkState() == Qt.CheckState.PartiallyChecked:
            return self.previous
        return set(self.keys) if self.isChecked() else set()


def _topics(
    grid: QGridLayout,
    column: int,
    master: QCheckBox,
    groups: dict[str, tuple[str, ...]],
    selected: tuple[str, ...],
) -> list[_Topic]:
    boxes = [_Topic(title, keys, selected) for title, keys in groups.items()]

    def sync_master() -> None:
        master.setChecked(any(box.isChecked() for box in boxes))

    def sync_topics(checked: bool) -> None:
        if checked and any(box.isChecked() for box in boxes):
            return
        for box in boxes:
            with QSignalBlocker(box):
                box.setChecked(checked)

    sync_master()
    master.toggled.connect(sync_topics)
    for row, box in enumerate(boxes, 1):
        grid.addWidget(box, row, column)
        box.toggled.connect(sync_master)
    return boxes


class AssistantDialog(QDialog):
    def __init__(
        self,
        parent: QWidget,
        p: Preferences,
        history: list[Card],
        source: Callable[[Card], None],
        vote: Callable[[Card, int], None],
    ):
        super().__init__(parent)
        self.setWindowTitle("Here · Asistente del proyecto")
        self.resize(620, min(770, self.screen().availableGeometry().height() - 65))
        theme = desktop_theme()
        self.setStyleSheet(
            stylesheet(theme)
            + f"""
            QTabBar::tab {{ height: 46px; }}
            QWidget#assistantPreferences {{ background:{theme.canvas}; }}
            QWidget#assistantPreferences QLineEdit {{ placeholder-text-color:{theme.secondary}; }}
            QCheckBox::indicator {{
                width:14px; height:14px; border-radius:4px;
                background:{theme.surface}; border:1px solid {theme.secondary};
            }}
            QCheckBox::indicator:checked, QCheckBox::indicator:indeterminate {{
                background:#654be9; border:1px solid #654be9;
            }}
            QCheckBox::indicator:hover {{ border:1px solid {theme.accent}; }}
            QCheckBox:disabled, QLabel:disabled {{ color:{theme.secondary}; }}
            QCheckBox::indicator:disabled:checked, QCheckBox::indicator:disabled:indeterminate,
            QSlider::handle:horizontal:disabled, QSlider::sub-page:horizontal:disabled {{
                background:{theme.secondary}; border-color:{theme.secondary};
            }}
            QToolButton[role="helpBadge"] {{
                padding:0; min-height:0; border:1px solid {theme.edge}; border-radius:11px;
                color:{theme.secondary}; background:{theme.surface};
            }}
            QToolButton[role="helpBadge"]:focus, QToolButton[role="helpBadge"]:hover {{
                border:2px solid {theme.accent}; color:{theme.accent};
            }}
            QLabel[role="validation"] {{ color:{theme.danger}; font-size:13px; }}
            QPushButton#advanced {{ text-align:left; }}
            QCheckBox#assistantActive {{
                background:{theme.soft}; border-radius:9px; padding:10px; font-weight:600;
            }}
            QLabel[role="sliderValue"] {{
                background:{theme.soft}; color:{theme.accent}; border-radius:7px;
                font-weight:600; padding:4px 0;
            }}
            QSlider::handle:horizontal:focus {{ border:2px solid {theme.ink}; }}
            QPlainTextEdit, QListWidget {{
                color:{theme.ink}; background:{theme.surface}; border:1px solid {theme.edge};
                border-radius:7px; padding:5px;
            }}
            QListWidget::item:selected {{background:{theme.soft}; color:{theme.accent};}}
        """
        )
        layout = QVBoxLayout(self)
        tabs = QTabWidget()
        layout.addWidget(tabs)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        page = QWidget()
        page.setObjectName("assistantPreferences")
        scroll.setWidget(page)
        tabs.addTab(scroll, "Preferencias")
        stack = QVBoxLayout(page)
        stack.setSpacing(10)
        stack.setContentsMargins(14, 14, 14, 14)
        self.active = _Checkbox("Mostrar ayuda junto al Halo durante la grabación")
        self.active.setObjectName("assistantActive")
        self.active.setChecked(p.enabled)
        stack.addWidget(self.active)
        options = QWidget()
        stack.addWidget(options)
        stack.addStretch()
        form = _Form(options)
        form.setContentsMargins(0, 0, 0, 0)
        form.setColumnStretch(1, 1)
        form.setVerticalSpacing(10)
        self._identity(form, p)
        self._assistance(form, p)
        self._advanced(form, p)
        options.setEnabled(p.enabled)
        self.active.toggled.connect(options.setEnabled)
        self.active.toggled.connect(self._clear_error)
        self.wake.textChanged.connect(self._clear_error)
        self._tabs = tabs
        self._scroll = scroll

        past = QWidget()
        tabs.addTab(past, "Historial")
        panel = QVBoxLayout(past)
        panel.addWidget(
            label(
                "Se borra al cambiar de proyecto, actualizar el contexto o cerrar Here.",
                "note",
            )
        )
        items = QListWidget()
        items.setWordWrap(True)
        items.setSpacing(4)
        panel.addWidget(items)
        viewer = QPlainTextEdit()
        viewer.setReadOnly(True)
        panel.addWidget(viewer)
        row = QHBoxLayout()
        panel.addLayout(row)
        link = QPushButton("Ver fuente")
        yes = QPushButton("Útil")
        no = QPushButton("No útil")
        for b in (link, yes, no):
            row.addWidget(b)
            b.setEnabled(False)
        cards = list(reversed(history))

        def select(index: int) -> None:
            if index < 0:
                return
            card = cards[index]
            viewer.setPlainText(detail(card))
            link.setText("Ver fuentes" if card.consulted_urls else "Ver fuente")
            link.setEnabled(bool(card.url or card.meeting_id or card.consulted_urls))
            yes.setEnabled(card.feedback != 1)
            no.setEnabled(card.feedback != -1)

        def rate(value: int) -> None:
            index = items.currentRow()
            vote(cards[index], value)
            cards[index] = replace(cards[index], feedback=value)
            yes.setEnabled(value != 1)
            no.setEnabled(value != -1)

        items.currentRowChanged.connect(select)
        link.clicked.connect(lambda: source(cards[items.currentRow()]))
        yes.clicked.connect(lambda: rate(1))
        no.clicked.connect(lambda: rate(-1))
        items.addItems([c.title + " · " + c.body[:65].replace("\n", " ") for c in cards])
        if cards:
            items.setCurrentRow(0)
        else:
            viewer.setPlaceholderText("Todavía no hay tarjetas en este proyecto.")
        buttons = QDialogButtonBox()
        buttons.addButton("Cancelar", QDialogButtonBox.ButtonRole.RejectRole)
        save = buttons.addButton("Guardar", QDialogButtonBox.ButtonRole.AcceptRole)
        save.setProperty("role", "primary")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _identity(self, form: _Form, p: Preferences) -> None:
        self.wake = QLineEdit(p.wake)
        self.wake.setMaxLength(32)
        self.wake.setPlaceholderText("Ej: Here, Nova, Leo, Maya")
        form.field(
            "Nombre para llamar al asistente",
            self.wake,
            "Decí este nombre para invocar al asistente de inmediato, sin esperar pausas. "
            "Con IA y red habilitadas, el pedido queda fuera del cupo proactivo.",
        )
        self.wake_error = label(
            "Ingresá un nombre para llamar al asistente mientras la ayuda esté activa.",
            "validation",
        )
        self.wake_error.hide()
        form.full(self.wake_error)

        self.city = QLineEdit(p.city)
        self.city.setMaxLength(80)
        self.city.setPlaceholderText("Opcional · ej: Montevideo, Uruguay")
        form.field(
            "Ciudad o región",
            self.city,
            "Orienta el clima, la moneda, el país y las búsquedas locales. "
            "Las consultas en línea pueden incluir esta ubicación.",
        )

        self.level = _PreferenceChoice()
        self.level.addItems(["Discreta", "Equilibrada", "Súper activa"])
        self.level.setCurrentIndex(p.intensity)
        form.field(
            "Iniciativa",
            self.level,
            "Elegí cuándo puede intervenir el asistente sin que lo llames.",
        )
        self.level_hint = label(_LEVEL_HINTS[p.intensity], "note")
        self.level.currentIndexChanged.connect(lambda i: self.level_hint.setText(_LEVEL_HINTS[i]))
        form.full(self.level_hint)

        self.hourly = QSlider(Qt.Orientation.Horizontal)
        self.hourly.setRange(1, MAX_HOURLY_CARDS)
        self.hourly.setPageStep(5)
        self.hourly.setValue(p.hourly)
        self.hourly.setMinimumHeight(28)
        value = QLabel(str(p.hourly))
        value.setProperty("role", "sliderValue")
        value.setAlignment(Qt.AlignmentFlag.AlignCenter)
        value.setFixedWidth(44)
        self.hourly.valueChanged.connect(lambda n: value.setText(str(n)))
        slider = QHBoxLayout()
        slider.addWidget(self.hourly)
        slider.addWidget(value)
        form.field(
            "Tarjetas por hora",
            self.hourly,
            "Máximo de tarjetas proactivas en los últimos 60 minutos.",
            slider,
        )

        self.reading = _PreferenceChoice()
        for preset, title in (("short", "Corto"), ("medium", "Medio"), ("long", "Largo")):
            self.reading.addItem(f"{title} (base {READING_SECONDS[preset]} s)", preset)
        self.reading.setCurrentIndex(self.reading.findData(p.reading_time))
        form.field(
            "Tiempo de lectura",
            self.reading,
            "Tiempo base para un mensaje breve; los textos más largos se extienden "
            "automáticamente según palabras y líneas.",
        )

    def _assistance(self, form: _Form, p: Preferences) -> None:
        form.full(label("Ayudas", "heading"))
        self.local_help = _Checkbox("Ayudas en tu equipo")
        self.ai = _Checkbox("Asistente inteligente (OpenAI)")
        self.ai.setChecked(p.ai)
        # A legacy profile may allow AI memory while denying automatic questions.
        self._ai_categories = _AI.intersection(p.categories)
        self.ai.toggled.connect(self._change_ai)
        self.web = _Checkbox("Búsqueda en internet")
        form.option(
            self.local_help,
            "Cálculos, hora local, fechas, conversiones y memoria local sin internet.",
        )
        form.option(
            self.ai,
            "Responde dudas y sugiere ideas. Al activarlo se habilitan el contexto reciente, "
            "las tareas y temas del proyecto y la consolidación final. "
            "Podés ajustar cada permiso en Opciones avanzadas.",
        )
        form.option(
            self.web,
            "Consulta clima, tipo de cambio, definiciones, distancias, lugares y "
            "datos actuales mediante OpenAI y buscadores.",
        )
        self.request_preset = _PreferenceChoice()
        for limit, title in _REQUESTS.items():
            self.request_preset.addItem(f"{title} ({limit}/h)", limit)
        if p.requests not in _REQUESTS:
            self.request_preset.addItem(f"Personalizado ({p.requests}/h)", p.requests)
        self.request_preset.setCurrentIndex(self.request_preset.findData(p.requests))
        form.field(
            "Uso de consultas",
            self.request_preset,
            "Limita las consultas automáticas por hora. Con IA activa y un cupo mayor a cero, "
            "los pedidos por nombre quedan fuera del límite. "
            "Sin red bloquea todo envío del asistente.",
        )
        self.network_note = label("", "note")
        form.full(self.network_note)
        self.ai.toggled.connect(self._network_status)
        self.web.toggled.connect(self._network_status)
        self.request_preset.currentIndexChanged.connect(self._network_status)
        self._network_status()

    def _change_ai(self, enabled: bool) -> None:
        self._ai_categories = _AI if enabled else frozenset()

    def _network_status(self) -> None:
        online = self.ai.isChecked() or self.web.isChecked()
        self.request_preset.setEnabled(online)
        note = (
            "La IA puede enviar a OpenAI la charla, datos del proyecto y la transcripción final. "
            "La web comparte consultas con OpenAI y buscadores. Puede haber cargos."
        )
        if online and self.request_preset.currentData() == 0:
            note = "Sin red bloquea los envíos. Elegí otro nivel para habilitarlos. " + note
        if self.ai.isChecked() and self._ai_categories != _AI:
            note += " Para incluir preguntas y sugerencias, desactivá y reactivá la IA."
        self.network_note.setText(note)

    def _advanced(self, form: _Form, p: Preferences) -> None:
        self.advanced_toggle = QPushButton("▸ Opciones avanzadas")
        self.advanced_toggle.setObjectName("advanced")
        self.advanced_toggle.setAccessibleName("Opciones avanzadas")
        self.advanced_toggle.setAutoDefault(False)
        self.advanced_toggle.setCheckable(True)
        form.full(self.advanced_toggle)
        self.advanced_panel = QWidget()
        self.advanced_panel.hide()
        form.full(self.advanced_panel)
        self.advanced_toggle.toggled.connect(self._expand)

        panel = QVBoxLayout(self.advanced_panel)
        panel.setContentsMargins(0, 0, 0, 0)
        panel.addWidget(label("Privacidad y memoria con IA", "heading"))
        self.conversation_context = _Checkbox("Usar contexto reciente de la charla (90 s)")
        self.project_context = _Checkbox("Reconocer tareas y temas del proyecto en vivo")
        self.final_memory_ai = _Checkbox("Consolidar memoria y título con IA al finalizar")
        for box, saved, tip in (
            (
                self.conversation_context,
                p.conversation_context,
                "Envía a OpenAI frases recientes filtradas de esta grabación.",
            ),
            (
                self.project_context,
                p.project_context,
                "Comparte con OpenAI títulos breves de tareas abiertas y temas del proyecto. "
                "Excluye reuniones privadas.",
            ),
            (
                self.final_memory_ai,
                p.final_memory_ai,
                "Al guardar una reunión no privada, envía a OpenAI la transcripción final, "
                "tareas y datos del proyecto para actualizar la memoria y el título.",
            ),
        ):
            box.setEnabled(p.ai)
            box.setChecked(p.ai and saved)
            self.ai.toggled.connect(box.setEnabled)
            self.ai.toggled.connect(box.setChecked)
            panel.addLayout(_with_help(box, tip))

        panel.addWidget(label("Ajuste fino de ayudas", "heading"))
        grid = QGridLayout()
        panel.addLayout(grid)
        grid.addWidget(label("Locales", "note"), 0, 0)
        grid.addWidget(label("Web", "note"), 0, 1)
        local = _topics(grid, 0, self.local_help, _LOCAL, p.categories)
        # Older profiles can list every category even when web access was denied.
        web = _topics(grid, 1, self.web, _WEB, p.categories if p.web else ())
        self._topics = local + web

    def _expand(self, expanded: bool) -> None:
        self.advanced_toggle.setText(("▾" if expanded else "▸") + " Opciones avanzadas")
        self.advanced_panel.setVisible(expanded)
        if expanded:
            QTimer.singleShot(0, self, self._reveal_advanced)

    def _reveal_advanced(self) -> None:
        if self.advanced_panel.isVisible():
            self._scroll.ensureWidgetVisible(self.advanced_panel, 0, 12)

    def _clear_error(self) -> None:
        if not self.active.isChecked() or self.wake.text().strip():
            self.wake_error.hide()

    def accept(self) -> None:
        if self.active.isChecked() and not self.wake.text().strip():
            self._tabs.setCurrentIndex(0)
            self.wake_error.show()
            self.wake.setFocus()
            self._scroll.ensureWidgetVisible(self.wake)
            return
        super().accept()

    def preferences(self) -> Preferences:
        categories = {key for box in self._topics for key in box.selected()}
        if self.ai.isChecked():
            categories.update(self._ai_categories)
        return Preferences(
            enabled=self.active.isChecked(),
            wake=self.wake.text().strip(),
            city=self.city.text().strip(),
            ai=self.ai.isChecked(),
            conversation_context=self.ai.isChecked() and self.conversation_context.isChecked(),
            meeting_context=False,
            project_context=self.ai.isChecked() and self.project_context.isChecked(),
            final_memory_ai=self.ai.isChecked() and self.final_memory_ai.isChecked(),
            live_memory=False,
            web=self.web.isChecked(),
            categories=tuple(key for key in CATEGORIES if key in categories),
            intensity=self.level.currentIndex(),
            hourly=self.hourly.value(),
            requests=self.request_preset.currentData(),
            reading_time=self.reading.currentData(),
        )
