"""Project-local evidence reader and reusable searches."""

from __future__ import annotations

from here.memory.models import Citation
from here.memory.project_memory import Evidence, collect, digest, search
from here.ui.bridge import BackgroundJobs
from here.ui.theme import ChoiceBox
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
)

_PREP = {
    "Bloqueo": "¿Qué falta para destrabarlo?",
    "Tarea": "¿Quién se ocupa y para cuándo?",
    "Cambio": "¿A quién hay que avisarle?",
    "Decisión": "¿Sigue vigente el acuerdo?",
    "Pregunta": "¿Ya tenemos una respuesta?",
}


class MemoryDialog(QDialog):
    openRequested = Signal(str)

    def __init__(self, store, project_id, parent=None):
        super().__init__(parent)
        self._store = store
        self._project_id = project_id
        self._rows: list[Evidence] = []
        self._project: dict = {}
        self.citation: Citation | None = None
        self.setWindowTitle("Memoria del proyecto")
        self.resize(780, 570)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 18, 22, 18)
        layout.setSpacing(10)
        self.title = QLabel("Memoria del proyecto")
        self.title.setTextFormat(Qt.TextFormat.PlainText)
        self.title.setProperty("role", "title")
        layout.addWidget(self.title)
        modes = QHBoxLayout()
        self.mode = ChoiceBox()
        self.mode.setAccessibleName("Vista del proyecto")
        self.mode.addItems(
            [
                "Resumen acumulado",
                "Línea de tiempo",
                "Preparar próxima reunión",
                "Tareas y plazos",
                "Consultas",
            ]
        )
        self.mode.currentIndexChanged.connect(self._render)
        modes.addWidget(self.mode, 1)
        self.history = ChoiceBox()
        self.history.setAccessibleName("Historial local de consultas")
        self.history.activated.connect(self._reuse)
        modes.addWidget(self.history, 1)
        self.clear_history = QPushButton("Borrar historial")
        self.clear_history.clicked.connect(lambda: self._save([]))
        modes.addWidget(self.clear_history)
        layout.addLayout(modes)
        bar = QHBoxLayout()
        self.question = QLineEdit()
        self.question.setAccessibleName("Consulta local")
        self.question.setPlaceholderText("Preguntá por un tema, una decisión o una tarea")
        self.question.setMaxLength(300)
        self.question.returnPressed.connect(self._ask)
        bar.addWidget(self.question, 1)
        self.find_button = QPushButton("Buscar")
        self.find_button.clicked.connect(self._ask)
        bar.addWidget(self.find_button)
        layout.addLayout(bar)
        note = QLabel(
            "Búsqueda local por conceptos y glosario. Las categorías son sugerencias. "
            "Verificá responsables, plazos y estado en la fuente."
        )
        note.setProperty("role", "note")
        note.setWordWrap(True)
        layout.addWidget(note)
        self.results = QListWidget()
        self.results.setAccessibleName("Fragmentos citados")
        self.results.setWordWrap(True)
        self.results.setSpacing(5)
        self.results.itemActivated.connect(self._open)
        self.results.currentRowChanged.connect(self._selection)
        layout.addWidget(self.results, 1)
        footer = QHBoxLayout()
        self.status = QLabel("Leyendo el proyecto…")
        self.status.setWordWrap(True)
        self.status.setProperty("role", "note")
        footer.addWidget(self.status, 1)
        self.more = QPushButton("Ver más")
        self.more.clicked.connect(self._more)
        self.more.hide()
        footer.addWidget(self.more)
        self.open_button = QPushButton("Ver fuente")
        self.open_button.clicked.connect(self._open)
        footer.addWidget(self.open_button)
        close = QPushButton("Cerrar")
        close.clicked.connect(self.reject)
        footer.addWidget(close)
        layout.addLayout(footer)
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
        self._jobs = BackgroundJobs()
        self._jobs.finished.connect(self._loaded)
        self.finished.connect(lambda: self._jobs.close())
        self._ready(False)
        self._jobs.submit(
            "project-memory",
            lambda: (
                store.project(project_id),
                collect(store, project_id),
            ),
        )

    def _ready(self, ready):
        for widget in (
            self.mode,
            self.question,
            self.history,
            self.clear_history,
            self.find_button,
        ):
            widget.setEnabled(ready)
        self.open_button.setEnabled(False)

    def _loaded(self, request, kind, value, error):
        if error is not None:
            self.status.setText("No se pudo leer el proyecto. Cerrá y volvé a intentar.")
            return
        self._project, self._rows = value
        self.title.setText(self._project["name"])
        self._ready(True)
        self._history()
        self._render()

    def _history(self):
        self.history.clear()
        self.history.addItem("Consultas recientes")
        self.history.addItems(self._project.get("history", []))
        self.clear_history.setEnabled(self.history.count() > 1)

    def _save(self, questions):
        try:
            self._store.configure(self._project_id, history=questions)
        except (ValueError, OSError, RuntimeError):
            self.status.setText("No se pudo guardar el historial.")
            return
        self._project["history"] = questions
        self._history()

    def _reuse(self, index):
        if index > 0:
            self.question.setText(self.history.itemText(index))
            self._ask()

    def _ask(self):
        question = self.question.text().strip()
        if not question:
            self.question.setFocus()
            return
        if self.mode.currentIndex() == 4:
            self._render()
        else:
            self.mode.setCurrentIndex(4)
        previous = self._project.get("history", [])
        self._save([question, *(item for item in previous if item != question)][:20])

    def _render(self):
        index = self.mode.currentIndex()
        self.results.clear()
        if index == 0:
            rows = digest(self._rows, self._project)
        elif index == 1:
            rows = [row for row in self._rows if row.kind in _PREP]
        elif index == 2:
            rows = [row for row in reversed(self._rows) if row.kind in _PREP][:12]
        elif index == 3:
            rows = [row for row in self._rows if row.kind == "Tarea"]
        else:
            rows = search(self._rows, self.question.text(), self._project.get("glossary", ""))
        self._matches = rows
        self._shown = 0
        self._more()
        if rows:
            self.results.setCurrentRow(0)

    def _more(self):
        rows = self._matches
        index = self.mode.currentIndex()
        for row in rows[self._shown : self._shown + 100]:
            header = _PREP[row.kind] if index == 2 else row.kind
            parts = [f"{header}   ·   {row.source}", row.text, row.assignment]
            item = QListWidgetItem("\n".join(filter(None, parts)))
            item.setData(Qt.ItemDataRole.UserRole, row)
            self.results.addItem(item)
        self._shown = self.results.count()
        self.more.setVisible(self._shown < len(rows))
        if rows:
            self.status.setText(f"{self.results.count()} de {len(rows)} fragmentos")
        else:
            self.status.setText("No hay fragmentos disponibles para esta vista o consulta.")

    def _selection(self, index):
        self.open_button.setEnabled(index >= 0)

    def _open(self):
        item = self.results.currentItem()
        if item:
            row = item.data(Qt.ItemDataRole.UserRole)
            self.citation = (
                Citation(row.meeting_id, row.revision_id, row.segment_id)
                if row.segment_id
                else None
            )
            self.openRequested.emit(row.meeting_id)
            self.accept()
