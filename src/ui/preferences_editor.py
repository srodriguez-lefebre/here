"""Edit the non-secret preferences stored in the per-user settings file."""

import sys
from pathlib import Path
from typing import get_args

from here.config.preferences import LogLevel, Preferences, PreferencesService, SettingsUnreadable
from here.output.ownership import LeaseBusy
from here.ui.theme import ChoiceBox
from here.windows_startup import NotFrozen, StartupRegistration
from PySide6.QtCore import Signal, Slot
from PySide6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QWidget,
)

_UNREADABLE = "No se pueden leer los ajustes de Here."
_STARTUP_REQUIRES_FROZEN = "Iniciar con Windows requiere la versión empaquetada de Here."
_STARTUP_UNREADABLE = "No se pudo consultar el inicio de Here con Windows."
_SAVE_FAILED = "No se pudieron guardar los ajustes de Here."
_SAVE_ERRORS = (SettingsUnreadable, LeaseBusy, OSError, ValueError)


class PreferencesEditor(QWidget):
    closeToTraySaved = Signal(bool)
    saved = Signal()
    failed = Signal()

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._service = PreferencesService()
        self._startup = StartupRegistration()
        self._baseline: dict[str, object] = {}
        layout = QFormLayout(self)
        layout.setContentsMargins(0, 6, 0, 0)
        layout.setVerticalSpacing(8)
        layout.setHorizontalSpacing(24)
        layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        self._mode = ChoiceBox(self)
        self._mode.setAccessibleName("Modo de inteligencia")
        self._mode.addItem("Local", "local")
        self._mode.addItem("Proveedor", "provider")
        self._model = QLineEdit(self)
        self._model.setAccessibleName("Modelo del proveedor")
        self._log_level = ChoiceBox(self)
        self._log_level.setAccessibleName("Nivel de registro")
        self._close_to_tray = QCheckBox("Mantener Here en la bandeja al cerrar", self)
        self._launch_at_login = QCheckBox("Iniciar Here con Windows", self)
        layout.addRow("Modo de inteligencia", self._mode)
        layout.addRow("Modelo del proveedor", self._model)
        layout.addRow("Nivel de registro", self._log_level)
        layout.addRow(self._close_to_tray)
        layout.addRow(self._launch_at_login)
        self._startup_status = QLabel(self)
        self._startup_status.setProperty("role", "note")
        self._startup_status.setWordWrap(True)
        layout.addRow(self._startup_status)

        self.save_button = QPushButton("Guardar y cerrar", self)
        self.save_button.setProperty("role", "primary")
        self.save_button.setAutoDefault(False)
        self.save_button.clicked.connect(self._save)
        layout.addRow(self.save_button)
        self._status = QLabel(self)
        self._status.setWordWrap(True)
        layout.addRow(self._status)
        self.refresh()

    def refresh(self) -> None:
        """Reload the stored values without writing the preferences file."""
        try:
            current = self._service.load()
        except SettingsUnreadable:
            self._baseline.clear()
            self.setEnabled(False)
            self.save_button.setEnabled(False)
            self._status.setText(_UNREADABLE)
            return
        self.setEnabled(True)
        self.save_button.setEnabled(True)
        self._show_preferences(current)
        self._status.clear()

    def _show_preferences(self, current: Preferences) -> None:
        self._mode.setCurrentIndex(self._mode.findData(current.intelligence_mode))
        self._model.setText(current.intelligence_model)
        self._log_level.clear()
        for level in get_args(LogLevel):
            self._log_level.addItem(level, level)
        self._log_level.setCurrentIndex(self._log_level.findData(current.log_level))
        self._close_to_tray.setChecked(current.close_to_tray)
        self._show_startup_registration()
        self._baseline = self._displayed_values()

    def _show_startup_registration(self) -> None:
        enabled = False
        if not getattr(sys, "frozen", False):
            message = _STARTUP_REQUIRES_FROZEN
        else:
            try:
                enabled = self._startup.is_enabled()
            except OSError:
                message = _STARTUP_UNREADABLE
            else:
                message = ""
        self._launch_at_login.setChecked(enabled)
        self._launch_at_login.setEnabled(not message)
        self._launch_at_login.setToolTip(message)
        self._startup_status.setText(message)
        self._startup_status.setVisible(bool(message))

    def _displayed_values(self) -> dict[str, object]:
        return {
            "intelligence_mode": self._mode.currentData(),
            "intelligence_model": self._model.text(),
            "log_level": self._log_level.currentData(),
            "close_to_tray": self._close_to_tray.isChecked(),
            "launch_at_login": self._launch_at_login.isChecked(),
        }

    def _save_startup_registration(self, enabled: bool) -> None:
        if not getattr(sys, "frozen", False):
            raise NotFrozen(_STARTUP_REQUIRES_FROZEN)
        if self._startup.is_enabled() == enabled:
            return
        if enabled:
            self._startup.enable(Path(sys.executable))
        else:
            self._startup.disable()

    @Slot()
    def _save(self) -> None:
        if not self._baseline:
            return
        changes = {
            field: value
            for field, value in self._displayed_values().items()
            if value != self._baseline[field]
        }
        if not self._launch_at_login.isEnabled():
            changes.pop("launch_at_login", None)
        if not changes:
            self.saved.emit()
            return
        if "intelligence_model" in changes and not self._model.text().strip():
            self._status.setText("Ingresá un modelo del proveedor.")
            self._model.setFocus()
            self.failed.emit()
            return
        previous_startup_preference = None
        try:
            if "launch_at_login" in changes:
                previous_startup_preference = self._service.load().launch_at_login
            updated = self._service.update(**changes)
        except _SAVE_ERRORS as error:
            message = _SAVE_FAILED
            if isinstance(error, SettingsUnreadable):
                self._baseline.clear()
                self.setEnabled(False)
                self.save_button.setEnabled(False)
                message = _UNREADABLE
            self._status.setText(message)
            self.failed.emit()
            return

        message = "Ajustes guardados."
        startup_failed = False
        if previous_startup_preference is not None:
            try:
                self._save_startup_registration(updated.launch_at_login)
            except (NotFrozen, OSError):
                startup_failed = True
                message = "No se pudo cambiar el inicio de Here con Windows."
                if updated.launch_at_login != previous_startup_preference:
                    try:
                        updated = self._service.update(launch_at_login=previous_startup_preference)
                    except _SAVE_ERRORS:
                        message += " Tampoco se pudo restaurar la preferencia guardada."
        self._show_preferences(updated)
        self._status.setText(message)
        if "close_to_tray" in changes:
            self.closeToTraySaved.emit(updated.close_to_tray)
        if startup_failed:
            self.failed.emit()
        else:
            self.saved.emit()
