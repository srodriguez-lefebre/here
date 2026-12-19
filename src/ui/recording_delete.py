"""One explicit confirmation for managed deletion in Settings and the reader."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget


def confirm_recording(parent: QWidget, title: str, details: str, copies: int) -> QDialog:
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

    label("¿Eliminar esta grabación?", "heading")
    label(title or "Reunión sin título")
    label(details, "note")
    scope = "la biblioteca activa"
    if copies:
        scope += f" y {copies} " + ("copia administrada" if copies == 1 else "copias administradas")
    label(
        f"Se eliminará de {scope}. Esto incluye el audio y la transcripción de Here "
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
