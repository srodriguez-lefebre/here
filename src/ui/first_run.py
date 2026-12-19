"""Explain the application data and network boundaries on the first run."""

from pathlib import Path

from here.ui.identity import icon
from PySide6.QtCore import Qt
from PySide6.QtGui import QPainter, QPaintEvent, QPalette, QPen
from PySide6.QtWidgets import (
    QDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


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
        self.setWindowIcon(icon("here"))
        self.resize(570, 512)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(26, 24, 26, 24)
        layout.setSpacing(12)
        header = QHBoxLayout()
        header.setSpacing(12)
        logo = QLabel()
        logo.setPixmap(self.windowIcon().pixmap(42, 42))
        header.addWidget(logo)
        title = self._label("Te damos la bienvenida a Here")
        title.setProperty("role", "title")
        header.addWidget(title, 1)
        layout.addLayout(header)
        layout.addWidget(
            self._label(
                "La biblioteca y las grabaciones se guardan en este equipo. "
                "Podés recuperar sesiones localmente."
            )
        )

        folders = QFrame()
        folders.setProperty("role", "panel")
        paths = QFormLayout(folders)
        paths.setContentsMargins(16, 12, 16, 12)
        paths.setHorizontalSpacing(18)
        paths.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        for name, path in (("Biblioteca", data_dir), ("Sesiones", sessions_dir)):
            field = self._label(str(path))
            field.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            field.setAccessibleName(f"Carpeta de {name.lower()}")
            paths.addRow(name, field)
        folders.setMinimumHeight(paths.minimumSize().height() + 18)
        layout.addWidget(folders)

        provider = self._label("Transcripción y privacidad")
        provider.setProperty("role", "heading")
        layout.addWidget(provider)

        layout.addWidget(
            self._label(
                "Solo grabar y Local conservan el audio en este equipo. En Tiempo real y Por "
                "intervalos, al iniciar una grabación Here empieza a enviar audio a OpenAI en "
                "segundo plano. Con «Al finalizar» lo envía al detener la grabación. También "
                "se envía si pedís transcribir o reintentar en la nube."
            )
        )
        layout.addWidget(
            self._label(
                "Si activás la limpieza de texto, Here también envía la transcripción a OpenAI. "
                "Preguntar y Extraer funcionan en modo local. Estas acciones envían texto "
                "a OpenAI solo si elegís el modo proveedor. La asistencia en línea puede enviar "
                "consultas automáticas si la activás."
            )
        )
        status = "disponible" if credential_available else "ausente"
        key_info = self._label(f"Credencial de OpenAI {status}.")
        key_info.setProperty("role", "note")
        layout.addWidget(key_info)
        if not credential_available:
            layout.addWidget(
                self._label("Configurá OPENAI_API_KEY en el entorno o en .env para usar OpenAI.")
            )

        layout.addStretch()
        continue_button = FocusRingButton("Continuar", self)
        continue_button.setProperty("role", "primary")
        continue_button.setAccessibleName("Continuar")
        continue_button.setDefault(True)
        continue_button.clicked.connect(self.accept)
        layout.addWidget(continue_button, alignment=Qt.AlignmentFlag.AlignRight)

    def _label(self, text: str) -> QLabel:
        label = QLabel(text, self)
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setWordWrap(True)
        return label
