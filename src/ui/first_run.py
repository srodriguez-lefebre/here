"""Explain the application data and network boundaries on the first run."""

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QPainter, QPaintEvent, QPalette, QPen
from PySide6.QtWidgets import QDialog, QFormLayout, QLabel, QPushButton, QVBoxLayout, QWidget


class FocusRingButton(QPushButton):
    """Add a palette-aware focus cue to the native button rendering."""

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802 (Qt override)
        super().paintEvent(event)
        if self.hasFocus():
            painter = QPainter(self)
            painter.setPen(QPen(self.palette().color(QPalette.ColorRole.ButtonText), 2))
            painter.drawRect(self.rect().adjusted(3, 3, -4, -4))
            painter.end()


class FirstRunDialog(QDialog):
    def __init__(
        self,
        data_dir: Path,
        sessions_dir: Path,
        *,
        credential_available: bool,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Primera ejecución de Here")
        self.resize(520, 280)

        layout = QVBoxLayout(self)
        layout.addWidget(
            self._label(
                "La biblioteca y las grabaciones se guardan en este equipo. "
                "Podés recuperar sesiones localmente."
            )
        )

        paths = QFormLayout()
        for name, path in (("Biblioteca", data_dir), ("Sesiones", sessions_dir)):
            field = self._label(str(path))
            field.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            field.setAccessibleName(f"Carpeta de {name.lower()}")
            paths.addRow(name, field)
        layout.addLayout(paths)

        layout.addWidget(
            self._label(
                "Al iniciar una grabación, Here empieza a enviar audio a OpenAI para transcribir "
                "en segundo plano. Las acciones explícitas de transcripción manual o reintento "
                "también envían "
                "audio. "
                "Preguntar o extraer en modo proveedor envía texto. También podés usar "
                "Preguntar y Extraer en modo local."
            )
        )
        status = "disponible" if credential_available else "ausente"
        layout.addWidget(self._label(f"Credencial de OpenAI {status}."))
        layout.addWidget(
            self._label("Para usar el proveedor, configurá OPENAI_API_KEY en el entorno o en .env.")
        )

        continue_button = FocusRingButton("Continuar", self)
        continue_button.setDefault(True)
        continue_button.clicked.connect(self.accept)
        layout.addWidget(continue_button, alignment=Qt.AlignmentFlag.AlignRight)

    def _label(self, text: str) -> QLabel:
        label = QLabel(text, self)
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setWordWrap(True)
        return label
