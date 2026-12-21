"""Explicit confirmations for managed deletion in Settings, the reader and selection."""

from collections.abc import Callable
from dataclasses import dataclass

from here.memory.models import DeletionResult
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


@dataclass(frozen=True)
class SelectionDeletion:
    total: int
    completed: int
    pending: int

    @property
    def status(self) -> str:
        # Trigger recovery refresh even if only part of the selection changed.
        if self.pending:
            return "pending"
        return "completed" if self.completed else "rejected"

    def summary(self) -> str:
        if self.completed == self.total:
            return (
                "Grabación eliminada."
                if self.total == 1
                else f"{self.total} grabaciones eliminadas."
            )
        return (
            f"Se eliminaron {self.completed} de {self.total} grabaciones. "
            f"Quedaron {self.pending} pendientes y "
            f"{self.total - self.completed - self.pending} sin confirmar. Revisá Ajustes."
        )


def delete_selection(
    ids: tuple[str, ...], delete: Callable[[str], DeletionResult]
) -> SelectionDeletion:
    completed = pending = 0
    for identity in ids:
        try:
            result = delete(identity)
        except Exception:
            # Keep the confirmed count. Never retry an uncertain destructive operation.
            break
        if result.status == "completed":
            completed += 1
        elif result.status == "pending":
            pending += 1
        else:
            break
    return SelectionDeletion(len(ids), completed, pending)


def confirm_recording(
    parent: QWidget, title: str, details: str, copies: int, *, selection: tuple[str, ...] = ()
) -> QDialog:
    dialog = QDialog(parent)
    dialog.setWindowTitle("Confirmar eliminación")
    dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    dialog.resize(466, 258)
    layout = QVBoxLayout(dialog)
    layout.setContentsMargins(22, 20, 22, 18)
    layout.setSpacing(12)

    def label(text: str, role: str = "") -> None:
        item = QLabel(text, dialog)
        item.setTextFormat(Qt.TextFormat.PlainText)
        item.setWordWrap(True)
        if role:
            item.setProperty("role", role)
        layout.addWidget(item)

    if selection:
        label(f"¿Eliminar las {len(selection)} grabaciones seleccionadas?", "heading")
        rows = QListWidget(dialog)
        rows.setAccessibleName("Grabaciones que se eliminarán")
        rows.setSelectionMode(QListWidget.SelectionMode.NoSelection)
        rows.addItems(list(selection))
        rows.setWordWrap(True)
        rows.setFixedHeight(min(220, 16 + len(selection) * 58))
        layout.addWidget(rows)
    else:
        label("¿Eliminar esta grabación?", "heading")
        label(title or "Reunión sin título")
        label(details, "note")
    scope = "la biblioteca activa"
    if copies:
        scope += f" y {copies} " + ("copia administrada" if copies == 1 else "copias administradas")
    label(
        f"{'Se eliminarán' if selection else 'Se eliminará'} de {scope}. "
        "Esto incluye el audio y la transcripción de Here "
        "que se puedan verificar. Se conservan los archivos externos. "
        "Esta acción no se puede deshacer."
    )
    layout.addStretch()
    row = QHBoxLayout()
    row.addStretch()
    cancel = QPushButton("Cancelar", dialog)
    cancel.setDefault(True)
    cancel.clicked.connect(dialog.reject)
    row.addWidget(cancel)
    confirm = QPushButton("Eliminar", dialog)
    confirm.setProperty("role", "danger")
    confirm.setAutoDefault(False)
    confirm.clicked.connect(dialog.accept)
    row.addWidget(confirm)
    layout.addLayout(row)
    cancel.setFocus()
    return dialog
