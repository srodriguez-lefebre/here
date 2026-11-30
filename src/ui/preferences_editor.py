"""Edit the non-secret preferences stored in the per-user settings file."""

from typing import get_args

from here.config.preferences import LogLevel, Preferences, PreferencesService, SettingsUnreadable
from here.output.ownership import LeaseBusy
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
        layout.addRow("Modo de inteligencia", self._mode)
        layout.addRow("Modelo del proveedor", self._model)
        layout.addRow("Nivel de registro", self._log_level)
        layout.addRow(self._close_to_tray)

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
        self._baseline = self._displayed_values()

    def _displayed_values(self) -> dict[str, object]:
        return {
            "intelligence_mode": self._mode.currentData(),
            "intelligence_model": self._model.text(),
            "log_level": self._log_level.currentData(),
            "close_to_tray": self._close_to_tray.isChecked(),
        }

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
        try:
            updated = self._service.update(**changes)
        except SettingsUnreadable:
            self._baseline.clear()
            self.setEnabled(False)
            self._status.setText(_UNREADABLE)
        except (LeaseBusy, OSError, ValueError):
            self._status.setText("No se pudieron guardar los ajustes de Here.")
        else:
            self._show_preferences(updated)
            self._status.setText("Ajustes guardados.")
            if "close_to_tray" in changes:
                self.closeToTraySaved.emit(updated.close_to_tray)
