"""Edit the non-secret preferences stored in the per-user settings file."""

import sys
from pathlib import Path
from typing import get_args

from here.config.preferences import LogLevel, Preferences, PreferencesService, SettingsUnreadable
from here.output.ownership import LeaseBusy
from here.windows_startup import NotFrozen, StartupRegistration
from PySide6.QtCore import Signal, Slot
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QWidget,
)

_UNREADABLE = "No se pueden leer los ajustes de Here."
_STARTUP_REQUIRES_FROZEN = "Iniciar con Windows requiere la versión empaquetada de Here."


class PreferencesEditor(QWidget):
    closeToTraySaved = Signal(bool)

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._service = PreferencesService()
        self._baseline: dict[str, object] = {}
        layout = QFormLayout(self)

        self._mode = QComboBox(self)
        self._mode.addItem("Local", "local")
        self._mode.addItem("Proveedor", "provider")
        self._model = QLineEdit(self)
        self._log_level = QComboBox(self)
        self._close_to_tray = QCheckBox("Mantener Here en la bandeja al cerrar", self)
        self._launch_at_login = QCheckBox("Iniciar Here con Windows", self)
        layout.addRow("Modo de inteligencia", self._mode)
        layout.addRow("Modelo del proveedor", self._model)
        layout.addRow("Nivel de registro", self._log_level)
        layout.addRow(self._close_to_tray)
        layout.addRow(self._launch_at_login)
        if not getattr(sys, "frozen", False):
            self._launch_at_login.setEnabled(False)
            self._launch_at_login.setToolTip(_STARTUP_REQUIRES_FROZEN)
            layout.addRow(QLabel(_STARTUP_REQUIRES_FROZEN, self))

        self._save_button = QPushButton("Guardar ajustes", self)
        self._save_button.setAutoDefault(False)
        self._save_button.clicked.connect(self._save)
        layout.addRow(self._save_button)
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
            self._status.setText(_UNREADABLE)
            return
        self.setEnabled(True)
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
        self._launch_at_login.setChecked(current.launch_at_login)
        self._baseline = self._displayed_values()

    def _displayed_values(self) -> dict[str, object]:
        return {
            "intelligence_mode": self._mode.currentData(),
            "intelligence_model": self._model.text(),
            "log_level": self._log_level.currentData(),
            "close_to_tray": self._close_to_tray.isChecked(),
            "launch_at_login": self._launch_at_login.isChecked(),
        }

    def _set_startup_registration(self, registration: StartupRegistration, enabled: bool) -> None:
        if enabled:
            registration.enable(Path(sys.executable))
        else:
            registration.disable()

    @Slot()
    def _save(self) -> None:
        if not self._baseline:
            return
        changes = {
            field: value
            for field, value in self._displayed_values().items()
            if value != self._baseline[field]
        }
        if not changes:
            self.refresh()
            return
        if "intelligence_model" in changes and not self._model.text().strip():
            self._status.setText("Ingresá un modelo del proveedor.")
            return
        registration = StartupRegistration()
        restore_startup: bool | None = None
        if "launch_at_login" in changes:
            if not getattr(sys, "frozen", False):
                self._status.setText(_STARTUP_REQUIRES_FROZEN)
                return
            wanted = self._launch_at_login.isChecked()
            try:
                was_enabled = registration.is_enabled()
                if was_enabled != wanted:
                    self._set_startup_registration(registration, wanted)
                    restore_startup = was_enabled
            except NotFrozen:
                self._status.setText(_STARTUP_REQUIRES_FROZEN)
                return
            except OSError:
                self._status.setText("No se pudo cambiar el inicio de Here con Windows.")
                return
        try:
            updated = self._service.update(**changes)
        except (SettingsUnreadable, LeaseBusy, OSError, ValueError) as error:
            message = "No se pudieron guardar los ajustes de Here."
            if isinstance(error, SettingsUnreadable):
                self._baseline.clear()
                self.setEnabled(False)
                message = _UNREADABLE
            if restore_startup is not None:
                try:
                    self._set_startup_registration(registration, restore_startup)
                except (NotFrozen, OSError):
                    message += " Tampoco se pudo restaurar el inicio de Here con Windows."
            self._status.setText(message)
        else:
            self._show_preferences(updated)
            self._status.setText("Ajustes guardados.")
            if "close_to_tray" in changes:
                self.closeToTraySaved.emit(updated.close_to_tray)
