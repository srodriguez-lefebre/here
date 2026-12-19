"""Read the bundled build receipt for the desktop's About dialog."""

from __future__ import annotations

import importlib.metadata
import json
import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)


def _build_details(version: str) -> tuple[tuple[str, object], ...]:
    bundle = getattr(sys, "_MEIPASS", None)
    if not getattr(sys, "frozen", False) or not bundle:
        return ()
    path = Path(bundle) / "notices" / "build-provenance.json"
    try:
        provenance = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ()
    if not isinstance(provenance, dict):
        return ()
    if provenance.get("schema") != 1 or provenance.get("version") != version:
        return ()

    distributions = provenance.get("installed_distributions")
    pyinstaller = None
    if isinstance(distributions, dict):
        pyinstaller = next(
            (value for name, value in distributions.items() if name.casefold() == "pyinstaller"),
            None,
        )
    return (
        ("Commit de origen", provenance.get("source_commit")),
        ("Fecha de compilación (UTC)", provenance.get("build_date_utc")),
        ("Python", provenance.get("python")),
        ("PyInstaller", pyinstaller),
    )


class AboutDialog(QDialog):
    """Show local build information and the manual update procedure."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle("Acerca de Here")
        color = QApplication.palette().window().color().name()
        self.setStyleSheet(f"QDialog {{ background-color: {color}; }}")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        version = importlib.metadata.version("here")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 20)
        layout.setSpacing(16)
        heading = QLabel(f"Here  ·  {version}")
        heading.setProperty("role", "heading")
        layout.addWidget(heading)
        fields = QFormLayout()
        for name, value in _build_details(version):
            if isinstance(value, str) and value:
                label = QLabel(value)
                label.setTextFormat(Qt.TextFormat.PlainText)
                label.setTextInteractionFlags(
                    Qt.TextInteractionFlag.TextSelectableByMouse
                    | Qt.TextInteractionFlag.TextSelectableByKeyboard
                )
                fields.addRow(name, label)
        layout.addLayout(fields)

        procedure = QLabel(
            "Actualización manual. Cuando haya un instalador verificado disponible, "
            "cerrá Here con Salir y ejecutá el instalador de Windows con tu misma cuenta."
        )
        procedure.setWordWrap(True)
        layout.addWidget(procedure)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close_button = buttons.button(QDialogButtonBox.StandardButton.Close)
        close_button.setText("Cerrar")
        close_button.setStyleSheet("QPushButton:focus { border: 2px solid palette(button-text); }")
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
