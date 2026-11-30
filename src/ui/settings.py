"""Settings controls for preparing and saving a local diagnostic snapshot."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import cast

from here.application.composition import RootAdmission
from here.application.diagnostics_export import DiagnosticsExport
from here.config.paths import get_data_dir
from here.ui.bridge import BackgroundJobs
from PySide6.QtCore import Qt, Slot
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QLabel,
    QListWidget,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


def _require_active_root(data_dir: Path) -> None:
    # Resolve on the worker while its admission still excludes a library cutover.
    if get_data_dir().absolute() != data_dir.absolute():
        raise ValueError("The diagnostic library is no longer active")


class SettingsDialog(QDialog):
    def __init__(
        self,
        data_dir: Path,
        jobs: BackgroundJobs,
        *,
        device_names: Callable[[], tuple[str, ...]],
        parent: QWidget,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Ajustes de Here")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self._data_dir = data_dir
        self._jobs = jobs
        self._device_names = device_names
        self._request: int | None = None
        self._closed = False
        self.finished.connect(self._mark_closed)

        layout = QVBoxLayout(self)
        location = QLabel(f"Biblioteca: {data_dir}", self)
        location.setTextFormat(Qt.TextFormat.PlainText)
        location.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        location.setWordWrap(True)
        layout.addWidget(location)
        self._export = QPushButton("Exportar diagnóstico…", self)
        self._export.clicked.connect(self._prepare)
        layout.addWidget(self._export)
        self._status = QLabel(self)
        layout.addWidget(self._status)
        close_button = QPushButton("Cerrar", self)
        close_button.clicked.connect(self.reject)
        layout.addWidget(close_button)
        self._jobs.finished.connect(self._finished)

    @Slot()
    def _mark_closed(self) -> None:
        self._closed = True

    @Slot()
    def _prepare(self) -> None:
        data_dir = self._data_dir
        export = DiagnosticsExport(data_dir, device_names=self._device_names())

        def prepare() -> tuple[DiagnosticsExport, list[str]]:
            with RootAdmission().work(data_dir):
                _require_active_root(data_dir)
                return export, export.describe()

        self._status.setText("Preparando vista previa…")
        self._export.setEnabled(False)
        self._request = self._jobs.submit("diagnostic-preview", prepare)

    @Slot(int, str, object, object)
    def _finished(self, request: int, kind: str, value: object, error: object) -> None:
        if request != self._request or not self.isVisible():
            return
        self._request = None
        if error is not None:
            self._export.setEnabled(True)
            self._status.setText("No se pudo preparar o guardar el diagnóstico.")
        elif kind == "diagnostic-preview":
            export, members = cast("tuple[DiagnosticsExport, list[str]]", value)
            self._status.clear()
            self._preview(export, members)
        else:
            self._export.setEnabled(True)
            self._status.setText("Diagnóstico guardado.")

    def _preview(self, export: DiagnosticsExport, members: list[str]) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("Vista previa del diagnóstico")
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel("Archivos que se incluirán en el ZIP:", dialog))
        listing = QListWidget(dialog)
        listing.setAccessibleName("Archivos del diagnóstico")
        listing.addItems(members)
        layout.addWidget(listing)
        confirm = QPushButton("Guardar", dialog)
        confirm.clicked.connect(dialog.accept)
        layout.addWidget(confirm)
        cancel = QPushButton("Cancelar", dialog)
        cancel.setDefault(True)
        cancel.clicked.connect(dialog.reject)
        layout.addWidget(cancel)
        dialog.rejected.connect(self._preview_cancelled)
        dialog.accepted.connect(lambda: self._choose_destination(export))
        dialog.open()

    @Slot()
    def _preview_cancelled(self) -> None:
        self._export.setEnabled(True)

    def _choose_destination(self, export: DiagnosticsExport) -> None:
        selected, _ = QFileDialog.getSaveFileName(
            self, "Guardar diagnóstico", "here-diagnostico.zip", "Archivos ZIP (*.zip)"
        )
        if self._closed:
            return
        if not selected:
            self._export.setEnabled(True)
            return
        data_dir = self._data_dir
        destination = Path(selected)

        def write() -> Path:
            with RootAdmission().work(data_dir):
                _require_active_root(data_dir)
                return export.write(destination)

        self._status.setText("Guardando diagnóstico…")
        self._request = self._jobs.submit("diagnostic-export", write)
