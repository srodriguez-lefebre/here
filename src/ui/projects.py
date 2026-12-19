"""Project and meeting editors shared by capture and library."""

from __future__ import annotations

from uuid import uuid4

from here.memory.project_memory import TEMPLATES
from here.memory.projects import is_private
from here.ui.theme import ChoiceBox
from PySide6.QtCore import QSignalBlocker
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


def populate(box, projects, selected):
    with QSignalBlocker(box):
        box.clear()
        for data in sorted(projects, key=lambda row: not row.get("favorite")):
            tile = QPixmap(12, 12)
            tile.fill(QColor(data.get("color", "#4475dd")))
            title = (
                ("★ " if data.get("favorite") else "") + data.get("icon", "") + " " + data["name"]
            )
            box.addItem(QIcon(tile), title.strip(), data["id"])
        box.setCurrentIndex(max(0, box.findData(selected)))


def choice(items, current):
    box = ChoiceBox()
    box.addItems(items)
    box.setCurrentText(current)
    return box


def amount(value):
    field = QDoubleSpinBox()
    field.setDecimals(5)
    field.setRange(0, 100000)
    field.setSingleStep(0.001)
    field.setValue(value)
    return field


class Editor(QDialog):
    def __init__(self, parent, title):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(430)
        layout = QVBoxLayout(self)
        self.form = QFormLayout()
        layout.addLayout(self.form)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Save).setText("Guardar")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("Cancelar")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


def edit_project(parent, store, identity):
    data = store.project(identity) if identity else {}
    rate, used, limit = store.budget(identity) if identity else (0.006, 0, 0)
    dialog = Editor(parent, "Editar proyecto" if identity else "Crear proyecto")
    name = QLineEdit(data.get("name", ""))
    name.setMaxLength(60)
    name.setEnabled(identity != "general")
    name.setObjectName("projectName")
    glyph = QLineEdit(data.get("icon", ""))
    glyph.setMaxLength(4)
    glyph.setPlaceholderText("Inicial o emoji")
    color = choice(["Azul", "Verde", "Violeta", "Naranja", "Rojo", "Gris"], "Azul")
    palette = ["#4475dd", "#269673", "#8a55c8", "#cd7226", "#ca4657", "#637085"]
    if data.get("color") in palette:
        color.setCurrentIndex(palette.index(data["color"]))
    favorite = QCheckBox("Favorito")
    favorite.setChecked(data.get("favorite", False))
    goal = choice(
        ["Trabajo", "Entrevista", "Ideas", "Personal", "Técnica"], data.get("goal", "Trabajo")
    )
    template = choice(list(TEMPLATES), data.get("template", "General"))
    glossary = QPlainTextEdit(data.get("glossary", ""))
    glossary.setPlaceholderText("Términos y equivalencias, uno por línea")
    glossary.setMaximumHeight(85)
    cost, cap = amount(rate), amount(limit)
    for label, widget in [
        ("Nombre", name),
        ("Ícono", glyph),
        ("Color", color),
        ("", favorite),
        ("Objetivo", goal),
        ("Plantilla", template),
        ("Glosario", glossary),
        ("USD por minuto", cost),
        ("Tope en USD", cap),
    ]:
        dialog.form.addRow(label, widget)
    note = QLabel(
        f"Transcripción estimada según duración guardada · USD {used:.5f}. "
        "Ajustá la tarifa según tu modelo. El tope 0 permite uso ilimitado. "
        "No incluye asistencia, consultas ni reintentos del proveedor."
    )
    note.setWordWrap(True)
    dialog.form.addRow(note)
    while dialog.exec():
        values = dict(
            name=name.text(),
            icon=glyph.text(),
            color=palette[color.currentIndex()],
            favorite=favorite.isChecked(),
            goal=goal.currentText(),
            template=template.currentText(),
            glossary=glossary.toPlainText(),
            rate=cost.value(),
            limit=cap.value(),
        )
        try:
            if identity:
                store.configure(identity, **values)
                return identity
            return store.create(**values)
        except ValueError as error:
            QMessageBox.warning(parent, "Proyecto", str(error))
    return None


class ProjectBar(QWidget):
    def __init__(self, parent):
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.selector = ChoiceBox()
        self.selector.setAccessibleName("Proyecto")
        self.selector.setMaximumWidth(210)
        row.addWidget(self.selector, 1)
        self.new = QPushButton("+ Proyecto")
        self.edit = QPushButton("Editar")
        for button in (self.new, self.edit):
            button.setProperty("role", "quiet")
            row.addWidget(button)
        row.addStretch(1)


def edit_meetings(parent, store, controller, ids):
    if not ids:
        return False
    single = len(ids) == 1
    values = store.get(ids[0])
    dialog = Editor(parent, "Organizar reunión" if single else f"Organizar {len(ids)} reuniones")
    project = ChoiceBox()
    populate(project, store.projects(), values["project_id"])
    dialog.form.addRow("Proyecto", project)
    changes: dict = {}
    if single:
        detail = controller.get_meeting(ids[0])
        favorite = QCheckBox("Favorita")
        favorite.setChecked(values.get("favorite", False))
        dialog.form.addRow("", favorite)
        notes = QPlainTextEdit(values.get("notes", ""))
        notes.setMaximumHeight(98)
        dialog.form.addRow("Notas personales", notes)
        tags = QLineEdit(", ".join(values.get("tags", [])))
        tags.setPlaceholderText("Separá las etiquetas con comas")
        dialog.form.addRow("Etiquetas", tags)
        who = ChoiceBox()
        who.addItem("Nuevo participante", None)
        aliases = values.get("aliases", {})
        for person in detail.participants:
            who.addItem(aliases.get(person.id, person.display_name), person.id)
        dialog.form.addRow("Participante", who)
        participant = QLineEdit()
        participant.setPlaceholderText("Nombre de participante")
        who.currentIndexChanged.connect(
            lambda: participant.setText(who.currentText() if who.currentData() else "")
        )
        dialog.form.addRow("Nombre en la reunión", participant)
        speaker = ChoiceBox()
        speaker.addItem("Sin asignar", None)
        for key in sorted(
            {
                s.speaker_key
                for s in detail.segments
                if s.speaker_key and s.revision_id == detail.meeting.active_revision_id
            }
        ):
            speaker.addItem(key, key)
        dialog.form.addRow("Asignar voz", speaker)
        if values.get("summary") and not is_private(values):
            summary = QPlainTextEdit(values["summary"])
            summary.setReadOnly(True)
            summary.setMaximumHeight(95)
            dialog.form.addRow("Resumen local", summary)
        unlink = QCheckBox("Separar del grupo")
        if values.get("group"):
            dialog.form.addRow(unlink)
    else:
        group = QCheckBox("Unir en un grupo sin modificar los originales")
        dialog.form.addRow(group)
    if not dialog.exec():
        return False
    if single:
        changes.update(
            favorite=favorite.isChecked(),
            notes=notes.toPlainText(),
            tags=[t.strip() for t in tags.text().split(",") if t.strip()],
        )
        if who.currentData():
            aliases[who.currentData()] = participant.text().strip() or who.currentText()
            changes["aliases"] = aliases
            if speaker.currentData():
                with controller._root_work():
                    controller._managed_memory().assign_speaker(
                        ids[0],
                        speaker.currentData(),
                        who.currentData(),
                        detail.meeting.active_revision_id,
                    )
        elif participant.text().strip():
            with controller._root_work():
                controller._managed_memory().add_meeting_participant(
                    ids[0], participant.text().strip(), speaker_key=speaker.currentData()
                )
        if unlink.isChecked() or project.currentData() != values["project_id"]:
            changes["group"] = None
    elif group.isChecked():
        changes["group"] = str(uuid4())
    store.update_many(ids, project_id=project.currentData(), **changes)
    return True
