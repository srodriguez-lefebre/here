"""Project preferences and transient intervention history."""

from collections.abc import Callable
from dataclasses import replace

from here.intelligence.assistant_types import (
    CATEGORIES,
    MAX_HOURLY_CARDS,
    MAX_HOURLY_REQUESTS,
    Card,
    Preferences,
)
from here.ui.assistant_card import label
from here.ui.theme import ChoiceBox, desktop_theme, stylesheet
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QStyle,
    QStyleOptionButton,
    QTabWidget,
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
            painter.drawPolyline([QPointF(-4, 0), QPointF(-1, 3), QPointF(4, -3)])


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
        self.resize(576, min(800, self.screen().availableGeometry().height() - 65))
        theme = desktop_theme()
        self.setStyleSheet(
            stylesheet(theme)
            + f"""
            QTabBar::tab {{ height: 46px; }}
            QWidget#assistantPreferences {{ background:{theme.canvas}; }}
            QCheckBox::indicator {{
                width:14px; height:14px; border-radius:4px;
                background:{theme.surface}; border:1px solid {theme.secondary};
            }}
            QCheckBox::indicator:checked {{
                background:#654be9; border:1px solid #654be9;
            }}
            QCheckBox::indicator:hover {{ border:1px solid {theme.accent}; }}
            QCheckBox#assistantActive {{
                background:{theme.soft}; border-radius:9px; padding:10px; font-weight:600;
            }}
            QLabel[role="sliderValue"] {{
                background:{theme.soft}; color:{theme.accent}; border-radius:7px;
                font-weight:600; padding:4px 0;
            }}
            QSlider::handle:horizontal:focus {{ border:2px solid {theme.ink}; }}
            QSpinBox, QPlainTextEdit, QListWidget {{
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
        form = QFormLayout()
        stack.addLayout(form)
        self.wake = QLineEdit(p.wake)
        self.wake.setMaxLength(32)
        self.wake.setPlaceholderText("Vacío desactiva la invocación")
        form.addRow("Nombre para llamar al asistente", self.wake)
        self.city = QLineEdit(p.city)
        self.city.setMaxLength(80)
        self.city.setPlaceholderText("Opcional")
        form.addRow("Ciudad o región", self.city)
        self.level = ChoiceBox()
        self.level.addItems(["Discreta", "Equilibrada", "Súper activa"])
        self.level.setCurrentIndex(p.intensity)
        form.addRow("Iniciativa", self.level)
        self.hourly = self._slider(form, "Tarjetas por hora", (1, MAX_HOURLY_CARDS), p.hourly)
        self.hourly.setToolTip("Máximo de tarjetas en los últimos 60 minutos.")
        self.reading = ChoiceBox()
        self.reading.setAccessibleName("Tiempo de lectura")
        for preset, title in (("short", "Corto"), ("medium", "Medio"), ("long", "Largo")):
            self.reading.addItem(title, preset)
        self.reading.setCurrentIndex(self.reading.findData(p.reading_time))
        self.reading.setToolTip(
            "Los mensajes más largos quedan visibles más tiempo automáticamente."
        )
        form.addRow("Tiempo de lectura", self.reading)
        stack.addWidget(label("Temas", "heading"))
        grid = QGridLayout()
        stack.addLayout(grid)
        self.boxes = {}
        for i, (key, name) in enumerate(zip(CATEGORIES, NAMES, strict=True)):
            box = _Checkbox(name)
            box.setChecked(key in p.categories)
            self.boxes[key] = box
            grid.addWidget(box, i // 3, i % 3)
        stack.addWidget(label("Consultas opcionales", "heading"))
        stack.addWidget(
            label(
                "Pueden generar cargos. Al activarlas, autorizás el envío automático a OpenAI "
                "de la pregunta o el tema detectado, que puede incluir datos privados. "
                "La web puede compartir consultas con buscadores e incluir tu ciudad o región. "
                "Las opciones de memoria permiten compartir datos del proyecto.",
                "note",
            )
        )
        self.ai = _Checkbox("OpenAI para preguntas y sugerencias")
        self.ai.setToolTip(
            "La IA evalúa preguntas y, según la iniciativa, comentarios de la charla. "
            "Recibe también la ciudad configurada y resúmenes de respuestas públicas. "
            "Si hace falta buscar en la web, se usan dos consultas del cupo horario."
        )
        self.ai.setChecked(p.ai)
        self.conversation_context = _Checkbox("Usar contexto reciente de la charla (90 s)")
        self.conversation_context.setToolTip(
            "Envía a OpenAI frases recientes filtradas de esta grabación. "
            "La biblioteca queda en tu equipo."
        )
        self.conversation_context.setChecked(p.ai and p.conversation_context)
        self.conversation_context.setEnabled(p.ai)
        self.meeting_context = _Checkbox("Usar frases de esta reunión al consultar pendientes")
        self.meeting_context.setToolTip(
            "Solo al preguntar por pendientes, se envían a OpenAI hasta 8 frases "
            "sobre posibles tareas. No se envía la biblioteca."
        )
        self.meeting_context.setChecked(p.ai and p.meeting_context)
        self.meeting_context.setEnabled(p.ai)
        self.live_memory = _Checkbox("Actualizar la memoria en vivo con IA")
        self.live_memory.setChecked(p.ai and p.live_memory)
        self.live_memory.setEnabled(p.ai)
        self.project_context = _Checkbox("Usar títulos de tareas y temas del proyecto en vivo")
        self.project_context.setToolTip(
            "Comparte con OpenAI solo títulos breves de tareas abiertas y etiquetas de temas "
            "del proyecto. No incluye transcripciones ni reuniones privadas."
        )
        self.project_context.setChecked(p.ai and p.project_context)
        self.project_context.setEnabled(p.ai)
        self.final_memory_ai = _Checkbox("Consolidar memoria del proyecto con IA al finalizar")
        self.final_memory_ai.setToolTip(
            "Al guardar una reunión no privada, envía la transcripción final, las tareas abiertas "
            "y datos del proyecto a OpenAI en una consulta para actualizar la memoria "
            "con citas verificadas."
        )
        self.final_memory_ai.setChecked(p.ai and p.final_memory_ai)
        self.final_memory_ai.setEnabled(p.ai)
        self.ai.toggled.connect(self._toggle_context)
        self.web = _Checkbox("Buscar en la web con OpenAI")
        self.web.setChecked(p.web)
        stack.addWidget(self.ai)
        stack.addWidget(self.conversation_context)
        stack.addWidget(self.meeting_context)
        stack.addWidget(self.live_memory)
        stack.addWidget(self.project_context)
        stack.addWidget(self.final_memory_ai)
        stack.addWidget(
            label(
                "La memoria en vivo envía a OpenAI frases con posibles cambios de tareas "
                "o acuerdos. Usa el cupo de consultas.",
                "note",
            )
        )
        stack.addWidget(self.web)
        self.requests = QSpinBox()
        self.requests.setRange(0, MAX_HOURLY_REQUESTS)
        self.requests.setValue(p.requests)
        quota_tip = (
            "El cupo limita las intervenciones proactivas. Con IA y red habilitadas "
            "(consultas > 0), llamar al asistente por su nombre siempre queda fuera del cupo."
        )
        self.hourly.setToolTip(quota_tip)
        self.requests.setToolTip(quota_tip)
        budget = QFormLayout()
        budget.addRow(
            "Consultas por hora (0 bloquea la red)", self._stepper(self.requests, "consultas")
        )
        stack.addLayout(budget)
        stack.addStretch()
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

    def _toggle_context(self, enabled: bool) -> None:
        self.conversation_context.setEnabled(enabled)
        self.meeting_context.setEnabled(enabled)
        self.live_memory.setEnabled(enabled)
        self.project_context.setEnabled(enabled)
        self.final_memory_ai.setEnabled(enabled)
        if not enabled:
            self.conversation_context.setChecked(False)
            self.meeting_context.setChecked(False)
            self.live_memory.setChecked(False)
            self.project_context.setChecked(False)
            self.final_memory_ai.setChecked(False)

    @staticmethod
    def _slider(
        form: QFormLayout, title: str, limits: tuple[int, int], value: int, suffix: str = ""
    ) -> QSlider:
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setAccessibleName(title)
        slider.setRange(*limits)
        slider.setPageStep(5)
        slider.setValue(value)
        slider.setMinimumHeight(28)
        badge = QLabel(f"{slider.value()}{suffix}")
        badge.setProperty("role", "sliderValue")
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge.setFixedWidth(50)
        slider.valueChanged.connect(lambda n: badge.setText(f"{n}{suffix}"))
        row = QHBoxLayout()
        row.setSpacing(12)
        row.addWidget(slider, 1)
        row.addWidget(badge)
        caption = QLabel(title)
        caption.setBuddy(slider)
        form.addRow(caption, row)
        return slider

    @staticmethod
    def _stepper(field: QSpinBox, name: str) -> QHBoxLayout:
        field.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        field.setAlignment(Qt.AlignmentFlag.AlignCenter)
        field.setAccessibleName(name.capitalize() + " por hora")
        row = QHBoxLayout()
        for text, method, action in (
            ("−", field.stepDown, "Reducir"),
            ("+", field.stepUp, "Aumentar"),
        ):
            button = QPushButton(text)
            button.setAccessibleName(action + " " + name + " por hora")
            button.setFixedWidth(38)
            button.setAutoDefault(False)
            button.clicked.connect(method)
            row.addWidget(button)
        row.insertWidget(1, field, 1)
        return row

    def preferences(self) -> Preferences:
        return Preferences(
            enabled=self.active.isChecked(),
            wake=self.wake.text().strip(),
            city=self.city.text().strip(),
            ai=self.ai.isChecked(),
            conversation_context=self.ai.isChecked() and self.conversation_context.isChecked(),
            meeting_context=self.ai.isChecked() and self.meeting_context.isChecked(),
            project_context=self.ai.isChecked() and self.project_context.isChecked(),
            final_memory_ai=self.ai.isChecked() and self.final_memory_ai.isChecked(),
            live_memory=self.ai.isChecked() and self.live_memory.isChecked(),
            web=self.web.isChecked(),
            categories=tuple(k for k, v in self.boxes.items() if v.isChecked()),
            intensity=self.level.currentIndex(),
            hourly=self.hourly.value(),
            requests=self.requests.value(),
            reading_time=self.reading.currentData(),
        )
