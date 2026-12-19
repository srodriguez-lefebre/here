"""Settings controls for local diagnostics and library administration."""

from __future__ import annotations

import ntpath
import os
import sys
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from threading import Event
from typing import TYPE_CHECKING, cast

from here.application.composition import RootAdmission
from here.application.diagnostics_export import DiagnosticsExport
from here.application.library_usage import LibraryUsage
from here.application.migration import MigrationProgress, MigrationResult
from here.config.paths import get_data_dir
from here.memory.models import DeletionResult, MeetingPage, MeetingQuery
from here.ui.bridge import BackgroundJobs
from here.ui.first_run import FocusRingButton
from here.ui.preferences_editor import PreferencesEditor
from here.ui.theme import ChoiceBox
from PySide6.QtCore import Qt, QTimer, Signal, Slot
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

if TYPE_CHECKING:
    from here.application.migration import LibraryDeletionResult


@dataclass(frozen=True)
class LibrarySettingsActions:
    prepare_move: Callable[[], bool]
    move: Callable[[Path, Callable[[MigrationProgress], None], Event], MigrationResult]
    usage: Callable[[], LibraryUsage]
    list_meetings: Callable[[MeetingQuery], MeetingPage]
    deletion_state: Callable[[], tuple[dict[str, int], tuple[str, ...]]]
    delete: Callable[[str], DeletionResult]
    restart: Callable[[], None]
    prepare_delete_library: Callable[[], bool] | None = None
    delete_library: Callable[[], LibraryDeletionResult] | None = None


def _require_active_root(data_dir: Path) -> None:
    # Resolve on the worker while its admission still excludes a library cutover.
    if get_data_dir().absolute() != data_dir.absolute():
        raise ValueError("The diagnostic library is no longer active")


def _windows_location(value: str) -> PureWindowsPath:
    path = PureWindowsPath(ntpath.normpath(value))
    if path.drive.startswith("\\\\?\\") and len(path.drive) == 6 and path.drive.endswith(":"):
        return PureWindowsPath(str(path)[4:])
    return path


def _move_location_warning(selected: str) -> str | None:
    if sys.platform != "win32":
        return None

    destination = _windows_location(selected)
    drive = destination.drive.lower()
    if drive.startswith("\\\\?\\unc\\") or (
        drive.startswith("\\\\") and not drive.startswith(("\\\\?\\", "\\\\.\\"))
    ):
        return "Elegiste una ubicación de red (UNC). ¿Querés continuar con el traslado?"

    if destination.is_absolute():
        for variable in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
            value = os.environ.get(variable)
            if value:
                root = _windows_location(value)
                if root.is_absolute() and destination.is_relative_to(root):
                    return "Elegiste una carpeta sincronizada por OneDrive. ¿Querés continuar?"
    return None


class SettingsDialog(QDialog):
    closeToTraySaved = Signal(bool)
    libraryDeletionFinished = Signal()

    def __init__(
        self,
        data_dir: Path,
        jobs: BackgroundJobs,
        *,
        device_names: Callable[[], tuple[str, ...]],
        parent: QWidget,
        library_actions: LibrarySettingsActions | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Ajustes de Here")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self._data_dir = data_dir
        self._jobs = jobs
        self._device_names = device_names
        self._actions = library_actions
        self._request: int | None = None
        self._meetings_request: int | None = None
        self._cancel_event: Event | None = None
        self._closed = False
        self._preparing_choice = False
        self._restarting = False
        self._deleting_library = False
        self.finished.connect(self._mark_closed)

        self.resize(600, 660)
        shell = QVBoxLayout(self)
        shell.setContentsMargins(22, 18, 22, 18)
        shell.setSpacing(12)
        title = QLabel("Ajustes")
        title.setProperty("role", "title")
        shell.addWidget(title)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        page = QWidget()
        page.setObjectName("settingsPage")
        scroll.setWidget(page)
        shell.addWidget(scroll, 1)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 4, 0)
        layout.setSpacing(10)
        editor = PreferencesEditor(self)
        editor.closeToTraySaved.connect(self.closeToTraySaved)
        preferences = QFrame()
        preferences.setProperty("role", "panel")
        panel = QVBoxLayout(preferences)
        panel.setContentsMargins(16, 14, 16, 14)
        general = QLabel("Preferencias")
        general.setProperty("role", "heading")
        panel.addWidget(general)
        panel.addWidget(editor)
        layout.addWidget(preferences)
        location = QLabel(f"Biblioteca: {data_dir}", self)
        location.setTextFormat(Qt.TextFormat.PlainText)
        location.setProperty("role", "note")
        location.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        location.setWordWrap(True)
        library = QFrame()
        library.setProperty("role", "panel")
        actions = QVBoxLayout(library)
        actions.setContentsMargins(16, 14, 16, 14)
        actions.setSpacing(9)
        heading = QLabel("Almacenamiento")
        heading.setProperty("role", "heading")
        actions.addWidget(heading)
        actions.addWidget(location)
        layout.addWidget(library)
        layout.addStretch()
        footer = QHBoxLayout()
        self._export = FocusRingButton("Exportar diagnóstico…", self)
        self._export.clicked.connect(self._prepare)
        footer.addWidget(self._export)
        self._status = QLabel(self)
        self._status.setTextFormat(Qt.TextFormat.PlainText)
        self._status.setWordWrap(True)
        shell.addWidget(self._status)
        if library_actions is not None:
            self._add_library_controls(actions)
            self._jobs.busyChanged.connect(self._busy_changed)
        close_button = QPushButton("Cerrar", self)
        close_button.clicked.connect(self.reject)
        self._close_button = close_button
        footer.addStretch()
        footer.addWidget(close_button)
        shell.addLayout(footer)
        self._jobs.finished.connect(self._finished)

    @property
    def deleting_library(self) -> bool:
        return self._deleting_library

    @Slot()
    def _mark_closed(self) -> None:
        self._closed = True

    @Slot()
    def reject(self) -> None:
        if self._deleting_library:
            return
        if self._cancel_event is not None:
            # The activation result still owns the desktop handoff until the
            # worker settles, including when this cancellation arrives late.
            self._cancel_move()
            return
        super().reject()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 (Qt override)
        if self._deleting_library:
            event.ignore()
            return
        if self._cancel_event is not None:
            self._cancel_move()
            event.ignore()
            return
        super().closeEvent(event)

    def _add_library_controls(self, layout: QVBoxLayout) -> None:
        self._next_meetings: str | None = None
        self._retained_counts: dict[str, int] = {}
        self._meeting_rows: dict[str, int] = {}
        self._move_button = QPushButton("Mover biblioteca…", self)
        self._move_button.clicked.connect(self._move_library)
        storage = QHBoxLayout()
        storage.addWidget(self._move_button)
        self._usage_button = QPushButton("Uso de disco", self)
        self._usage_button.clicked.connect(self._measure_disk_usage)
        storage.addWidget(self._usage_button)
        storage.addStretch()
        layout.addLayout(storage)
        self._usage_text = QLabel(self)
        self._usage_text.setTextFormat(Qt.TextFormat.PlainText)
        self._usage_text.setWordWrap(True)
        layout.addWidget(self._usage_text)
        self._move_updates: deque[MigrationProgress] = deque(maxlen=1)
        self._progress_timer = QTimer(self)
        self._progress_timer.setInterval(75)
        self._progress_timer.timeout.connect(self._show_move_progress)
        self._progress_bar = QProgressBar(self)
        self._progress_bar.setAccessibleName("Progreso del traslado")
        self._progress_bar.hide()
        layout.addWidget(self._progress_bar)
        self._cancel_button = QPushButton("Cancelar traslado", self)
        self._cancel_button.clicked.connect(self._cancel_move)
        self._cancel_button.hide()
        layout.addWidget(self._cancel_button)

        self._meetings = ChoiceBox(self)
        self._meetings.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._meetings.setAccessibleName("Reunión para eliminar")
        self._meetings.addItem("Elegí una reunión")
        self._meetings.currentIndexChanged.connect(self._meeting_changed)
        deletion = QHBoxLayout()
        deletion.addWidget(self._meetings, 1)
        layout.addLayout(deletion)
        self._meeting_description = QLabel(self)
        self._meeting_description.setTextFormat(Qt.TextFormat.PlainText)
        self._meeting_description.setWordWrap(True)
        layout.addWidget(self._meeting_description)
        self._more_meetings = QPushButton("Cargar más reuniones", self)
        self._more_meetings.clicked.connect(self._load_next_meetings)
        layout.addWidget(self._more_meetings)
        self._delete_button = QPushButton("Eliminar reunión…", self)
        self._delete_button.setProperty("role", "danger")
        self._delete_button.clicked.connect(self._confirm_delete)
        deletion.addWidget(self._delete_button)
        self._delete_button.setEnabled(False)
        self._erase_library = QPushButton("Borrar mis datos…", self)
        self._erase_library.clicked.connect(self._confirm_library_deletion)
        self._erase_library.setVisible(
            self._actions is not None and self._actions.delete_library is not None
        )
        layout.addWidget(self._erase_library)
        self._library_deletion_status = QLabel(self)
        self._library_deletion_status.setTextFormat(Qt.TextFormat.PlainText)
        self._library_deletion_status.setWordWrap(True)
        self._library_deletion_status.hide()
        layout.addWidget(self._library_deletion_status)
        self._more_meetings.hide()
        QTimer.singleShot(0, self._load_first_meetings)

    @Slot(bool)
    def _busy_changed(self, _busy: bool) -> None:
        self._update_actions()

    @Slot()
    def _measure_disk_usage(self) -> None:
        actions = self._actions
        if actions is None or self._jobs.busy:
            return
        self._usage_text.setText("Calculando uso de disco…")
        self._request = self._jobs.submit("settings-usage", actions.usage)

    def _show_disk_usage(self, usage: LibraryUsage | None) -> None:
        if usage is None:
            self._usage_text.setText("No se pudo verificar el uso de disco.")
            return
        self._usage_text.setText(
            f"Biblioteca: {usage.library_bytes:,} bytes\n"
            f"Audio administrado: {usage.managed_audio_bytes:,} bytes\n"
            f"Backups: {usage.backup_bytes:,} bytes"
        )

    def _update_actions(self) -> None:
        if self._actions is None:
            return
        available = not (
            self._jobs.busy or self._preparing_choice or self._restarting or self._closed
        )
        self._move_button.setEnabled(available)
        self._erase_library.setEnabled(available and not self._deleting_library)
        self._usage_button.setEnabled(available)
        self._meetings.setEnabled(available)
        self._more_meetings.setVisible(self._next_meetings is not None)
        self._more_meetings.setEnabled(available)
        self._delete_button.setEnabled(available and self._meetings.currentData() is not None)

    @Slot()
    def _load_first_meetings(self) -> None:
        if self._cancel_event is None:
            self._load_meetings(None)

    @Slot()
    def _load_next_meetings(self) -> None:
        if self._next_meetings is not None:
            self._load_meetings(self._next_meetings)

    def _load_meetings(self, cursor: str | None) -> None:
        actions = self._actions
        if (
            actions is None
            or self._closed
            or self._deleting_library
            or self._meetings_request is not None
        ):
            return

        def load() -> tuple[MeetingPage, dict[str, int], tuple[str, ...]]:
            page = actions.list_meetings(MeetingQuery(cursor=cursor, include_partial=True))
            counts, pending = actions.deletion_state()
            return page, counts, pending

        self._meetings_request = self._jobs.submit("settings-meetings", load)

    @Slot()
    def _meeting_changed(self) -> None:
        details = self._meetings.currentData(Qt.ItemDataRole.ToolTipRole)
        self._meeting_description.setText(details or "")
        self._update_actions()

    def _show_meetings(
        self, page: MeetingPage, counts: dict[str, int], pending: tuple[str, ...]
    ) -> None:
        self._next_meetings = page.next_cursor
        self._retained_counts = counts
        for summary in page.items:
            meeting = summary.meeting
            when = meeting.started_at or meeting.created_at
            self._add_meeting(
                meeting.id, meeting.title or "Reunión sin título", f"{when} · {meeting.id}"
            )
        for meeting_id in pending:
            self._add_meeting(meeting_id, "Eliminación pendiente", meeting_id)
        self._update_actions()

    def _add_meeting(self, meeting_id: str, title: str, details: str) -> None:
        row = self._meeting_rows.get(meeting_id)
        if row is None:
            row = self._meetings.count()
            self._meeting_rows[meeting_id] = row
            self._meetings.addItem(title, meeting_id)
        else:
            self._meetings.setItemText(row, title)
        self._meetings.setItemData(row, details, Qt.ItemDataRole.ToolTipRole)

    @Slot()
    def _move_library(self) -> None:
        actions = self._actions
        if actions is None or self._jobs.busy:
            return
        selected = QFileDialog.getExistingDirectory(
            self, "Elegir nueva carpeta de la biblioteca", str(self._data_dir.parent)
        )
        if self._closed or not selected:
            return
        warning = _move_location_warning(selected)
        if warning is not None:
            decision = QMessageBox.warning(
                self,
                "Ubicación de la biblioteca",
                warning,
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if self._closed or decision != QMessageBox.StandardButton.Yes:
                return
        if self._jobs.busy or not actions.prepare_move():
            self._status.setText("Esperá a que termine la operación en curso.")
            return
        destination = Path(selected)
        cancellation = Event()
        self._cancel_event = cancellation
        self._move_updates.clear()
        progress = self._move_updates.append
        self._status.setText("Preparando traslado…")
        self._progress_bar.setRange(0, 0)
        self._progress_bar.show()
        self._cancel_button.setEnabled(True)
        self._cancel_button.show()
        self._close_button.setEnabled(False)
        self._progress_timer.start()
        self._request = self._jobs.submit(
            "settings-move", lambda: actions.move(destination, progress, cancellation)
        )

    @Slot()
    def _cancel_move(self) -> None:
        if self._cancel_event is not None:
            self._cancel_event.set()
            self._cancel_button.setEnabled(False)
            self._status.setText("Cancelando traslado…")

    @Slot()
    def _show_move_progress(self) -> None:
        if not self._move_updates or (
            self._cancel_event is not None and self._cancel_event.is_set()
        ):
            return
        progress = self._move_updates.pop()
        phase = {
            "snapshot": "Preparando archivos…",
            "copy": "Copiando archivos…",
            "verify": "Verificando la copia…",
            "activate": "Activando la biblioteca nueva…",
        }
        self._status.setText(phase[progress.phase])
        self._progress_bar.setRange(0, progress.total_files)
        self._progress_bar.setValue(progress.completed_files)

    def _finish_move(self, result: MigrationResult | None) -> None:
        self._progress_timer.stop()
        self._progress_bar.hide()
        self._cancel_button.hide()
        self._cancel_event = None
        self._close_button.setEnabled(True)
        if result is not None and result.status == "completed" and self._actions is not None:
            self._restarting = True
            self._status.setText("Biblioteca trasladada. Volvé a abrir Here para usarla.")
            self._actions.restart()
        elif result is not None and result.status == "cancelled":
            self._status.setText("Traslado cancelado. Se conserva la biblioteca actual.")
        elif result is not None and result.status == "blocked":
            self._status.setText(
                "El traslado está bloqueado. Revisá la carpeta y el trabajo activo."
            )
        else:
            self._status.setText("No se pudo trasladar la biblioteca.")
        if not self._closed and not self._restarting and not self._meeting_rows:
            self._load_first_meetings()

    @Slot()
    def _confirm_delete(self) -> None:
        actions = self._actions
        meeting_id = self._meetings.currentData()
        if actions is None or meeting_id is None or self._jobs.busy:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Confirmar eliminación")
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        layout = QVBoxLayout(dialog)
        label = QLabel(dialog)
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setWordWrap(True)
        copies = self._retained_counts.get(meeting_id, 0)
        details = self._meetings.currentData(Qt.ItemDataRole.ToolTipRole) or meeting_id
        label.setText(
            f"¿Eliminar «{self._meetings.currentText()}»?\n{details}\n\n"
            f"Se eliminará de la biblioteca activa y de las {copies} copias administradas "
            "registradas cuya pertenencia se pueda verificar. Esto incluye los originales "
            "de audio y transcripción de las grabaciones de Here verificadas. Los datos "
            "ajenos a esta reunión y las rutas externas se conservan."
        )
        layout.addWidget(label)
        cancel = QPushButton("Cancelar", dialog)
        cancel.setDefault(True)
        cancel.clicked.connect(dialog.reject)
        layout.addWidget(cancel)
        confirm = QPushButton("Eliminar", dialog)
        confirm.clicked.connect(dialog.accept)
        layout.addWidget(confirm)
        self._preparing_choice = True
        self._update_actions()

        def finished(result: int) -> None:
            self._preparing_choice = False
            if self._closed:
                return
            if result == QDialog.DialogCode.Accepted:
                if self._jobs.busy:
                    self._status.setText("Esperá a que termine la operación en curso.")
                else:
                    self._status.setText("Eliminando la reunión…")
                    self._request = self._jobs.submit(
                        "settings-delete", lambda: actions.delete(meeting_id)
                    )
            self._update_actions()

        dialog.finished.connect(finished)
        dialog.open()

    @Slot()
    def _confirm_library_deletion(self) -> None:
        actions = self._actions
        if actions is None or self._jobs.busy or self._preparing_choice:
            return
        prepare = actions.prepare_delete_library
        delete = actions.delete_library
        if prepare is None or delete is None:
            return

        dialog = QDialog(self)
        dialog.setWindowTitle("Confirmar borrado de la biblioteca")
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        layout = QVBoxLayout(dialog)
        label = QLabel(
            "Se borrarán los datos administrados de la biblioteca activa y de todas sus "
            "copias administradas cuya pertenencia se pueda verificar. Se conservan "
            "las credenciales, los archivos ajenos y externos y los originales importados.",
            dialog,
        )
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setWordWrap(True)
        layout.addWidget(label)
        cancel = QPushButton("Cancelar", dialog)
        cancel.setDefault(True)
        cancel.clicked.connect(dialog.reject)
        layout.addWidget(cancel)
        confirm = QPushButton("Borrar", dialog)
        confirm.setAutoDefault(False)
        confirm.clicked.connect(dialog.accept)
        layout.addWidget(confirm)
        cancel.setFocus(Qt.FocusReason.OtherFocusReason)

        self._preparing_choice = True
        self._update_actions()

        def finished(result: int) -> None:
            self._preparing_choice = False
            if self._closed:
                return
            if result == QDialog.DialogCode.Accepted:
                if self._jobs.busy or not prepare():
                    self._show_library_deletion_status(
                        "Borrado bloqueado. Esperá a que termine la operación o se libere "
                        "el audio antes de volver a intentarlo."
                    )
                else:
                    self._deleting_library = True
                    self._close_button.setEnabled(False)
                    self._show_library_deletion_status("Borrando datos de la biblioteca…")
                    self._request = self._jobs.submit("settings-erase-library", delete)
                    if self._request is None:
                        self._finish_library_deletion(None)
            self._update_actions()

        dialog.finished.connect(finished)
        dialog.open()

    def _show_library_deletion_status(self, message: str) -> None:
        self._library_deletion_status.setText(message)
        self._library_deletion_status.show()

    def _finish_library_deletion(self, result: LibraryDeletionResult | None) -> None:
        self._deleting_library = False
        self._close_button.setEnabled(True)
        if result is None:
            self._show_library_deletion_status(
                "No se pudo completar el borrado. Podés volver a intentarlo aquí."
            )
            if not self._meeting_rows:
                self._load_first_meetings()
            return

        messages = {
            "completed": "Borrado de la biblioteca completado.",
            "pending": "El borrado sigue pendiente. Podés volver a intentarlo aquí.",
            "rejected": "Borrado bloqueado. Revisá las ubicaciones y el trabajo activo.",
        }
        root_statuses = {
            "completed": "borrado verificado",
            "pending": "pendiente de verificación o limpieza",
            "rejected": "bloqueado",
        }
        locations = [
            f"{entry.root} · {root_statuses.get(entry.status, 'pendiente de verificación')}"
            for entry in result.roots
        ]
        self._show_library_deletion_status("\n".join([messages[result.status], *locations]))
        if result.status != "rejected":
            self._meetings.clear()
            self._meeting_rows.clear()
            self._next_meetings = None
            self._meetings.addItem("Elegí una reunión")
            self.libraryDeletionFinished.emit()
        if result.status != "rejected" or not self._meeting_rows:
            self._load_first_meetings()

    def _finish_delete(self, result: DeletionResult | None) -> None:
        if result is not None and result.status == "completed":
            self._status.setText("Eliminación completada.")
            self._meetings.clear()
            self._meeting_rows.clear()
            self._meetings.addItem("Elegí una reunión")
            self._load_first_meetings()
        elif result is not None and result.status == "pending":
            if result.meeting_id is not None:
                self._add_meeting(result.meeting_id, "Eliminación pendiente", result.meeting_id)
                self._meeting_changed()
            message = "La eliminación sigue pendiente. Podés volver a intentarla aquí."
            pending_roots = getattr(result, "pending_roots", ())
            if pending_roots:
                locations = "\n".join(str(root) for root in pending_roots)
                message += f"\n\nUbicaciones pendientes\n{locations}"
            self._status.setText(message)
        else:
            self._status.setText("No se pudo eliminar la reunión.")

    @Slot()
    def _prepare(self) -> None:
        if self._request is not None or self._restarting:
            return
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
        if self._closed:
            return
        if kind == "settings-erase-library":
            # Settle this request even if the window is hidden. Exit waits for its ACK.
            if request == self._request:
                self._request = None
                self._finish_library_deletion(cast("LibraryDeletionResult | None", value))
                self._update_actions()
            return
        if kind == "settings-meetings":
            if request != self._meetings_request:
                return
            self._meetings_request = None
            if error is None:
                page, counts, pending = cast(
                    "tuple[MeetingPage, dict[str, int], tuple[str, ...]]", value
                )
                self._show_meetings(page, counts, pending)
            elif self._request is None and not self._preparing_choice:
                self._status.setText("No se pudo cargar la lista de reuniones.")
            self._update_actions()
            return
        if request != self._request or not self.isVisible():
            return
        self._request = None
        if kind == "settings-move":
            self._finish_move(cast("MigrationResult | None", value))
            if not self._closed:
                self._update_actions()
            return
        if kind == "settings-delete":
            self._finish_delete(cast("DeletionResult | None", value))
            self._update_actions()
            return
        if kind == "settings-usage":
            self._show_disk_usage(cast("LibraryUsage | None", value))
            return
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
