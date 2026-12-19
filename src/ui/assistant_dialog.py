"""Project preferences and transient intervention history."""

from collections.abc import Callable
from dataclasses import replace

from here.intelligence.assistant_types import CATEGORIES, Card, Preferences
from here.ui.assistant_card import label
from here.ui.theme import ChoiceBox, desktop_theme, stylesheet
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLineEdit,
    QListWidget,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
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
        self.resize(550, min(790, self.screen().availableGeometry().height() - 65))
        theme = desktop_theme()
        self.setStyleSheet(
            stylesheet(theme)
            + f"""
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
        scroll.setWidget(page)
        tabs.addTab(scroll, "Preferencias")
        stack = QVBoxLayout(page)
        stack.setSpacing(12)
        self.active = QCheckBox("Mostrar ayuda junto al Halo durante la grabación")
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
        form.addRow("Ciudad para clima y lugares", self.city)
        self.level = ChoiceBox()
        self.level.addItems(["Discreta", "Equilibrada", "Frecuente"])
        self.level.setCurrentIndex(p.intensity)
        form.addRow("Iniciativa", self.level)
        self.hourly = QSpinBox()
        self.hourly.setRange(1, 120)
        self.hourly.setValue(p.hourly)
        form.addRow("Tarjetas por hora", self.hourly)
        stack.addWidget(label("Temas", "heading"))
        grid = QGridLayout()
        stack.addLayout(grid)
        self.boxes = {}
        for i, (key, name) in enumerate(zip(CATEGORIES, NAMES, strict=True)):
            box = QCheckBox(name)
            box.setChecked(key in p.categories)
            self.boxes[key] = box
            grid.addWidget(box, i // 3, i % 3)
        stack.addWidget(label("Consultas opcionales", "heading"))
        stack.addWidget(
            label(
                "Pueden generar cargos. Al activarlas, autorizás el envío automático a OpenAI "
                "de la pregunta o el tema detectado, que puede incluir datos privados. "
                "La web puede compartir consultas con buscadores e incluir tu ciudad. "
                "La biblioteca queda en tu equipo.",
                "note",
            )
        )
        self.ai = QCheckBox("OpenAI para preguntas y sugerencias")
        self.ai.setChecked(p.ai)
        self.web = QCheckBox("Buscar en la web con OpenAI")
        self.web.setChecked(p.web)
        stack.addWidget(self.ai)
        stack.addWidget(self.web)
        self.requests = QSpinBox()
        self.requests.setRange(0, 30)
        self.requests.setValue(p.requests)
        budget = QFormLayout()
        budget.addRow("Consultas por hora (0 bloquea la red)", self.requests)
        stack.addLayout(budget)
        stack.addStretch()
        past = QWidget()
        tabs.addTab(past, "Historial")
        panel = QVBoxLayout(past)
        panel.addWidget(
            label(
                "Últimas tarjetas en memoria. Se borran al cambiar de proyecto o cerrar Here.",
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
            link.setEnabled(bool(card.url or card.meeting_id))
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

    def preferences(self) -> Preferences:
        return Preferences(
            enabled=self.active.isChecked(),
            wake=self.wake.text().strip(),
            city=self.city.text().strip(),
            ai=self.ai.isChecked(),
            web=self.web.isChecked(),
            categories=tuple(k for k, v in self.boxes.items() if v.isChecked()),
            intensity=self.level.currentIndex(),
            hourly=self.hourly.value(),
            requests=self.requests.value(),
        )
