"""Explain the application data and network boundaries on the first run."""

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QFormLayout, QLabel, QPushButton, QVBoxLayout, QWidget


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
            self._label("La biblioteca, las grabaciones y la recuperación son locales.")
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
                "Las acciones explícitas de transcripción o reintento envían audio a OpenAI. "
                "Preguntar o extraer en modo proveedor envía texto. También podés usar "
                "Preguntar y Extraer en modo local."
            )
        )
        status = "disponible" if credential_available else "ausente"
        layout.addWidget(self._label(f"Credencial de OpenAI: {status}."))
        layout.addWidget(
            self._label("Para usar el proveedor, configurá OPENAI_API_KEY en el entorno o en .env.")
        )

        continue_button = QPushButton("Continuar", self)
        continue_button.setDefault(True)
        continue_button.clicked.connect(self.accept)
        layout.addWidget(continue_button, alignment=Qt.AlignmentFlag.AlignRight)

    def _label(self, text: str) -> QLabel:
        label = QLabel(text, self)
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setWordWrap(True)
        return label
