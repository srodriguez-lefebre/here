"""Presentation preferences that are independent from recording state."""

from __future__ import annotations

from here.config.preferences import Preferences, PreferencesService
from here.output.ownership import LeaseBusy
from PySide6.QtCore import QObject, QSettings, Signal
from PySide6.QtGui import QColor

DEFAULT_ACCENT = "#6c63ff"


class VisualPreferences(QObject):
    accentChanged = Signal(QColor)
    saveFailed = Signal(str)

    def __init__(self, settings: QSettings | None = None) -> None:
        super().__init__()
        self._settings = settings or QSettings("here", "here")
        stored = str(self._settings.value("visual/accent", DEFAULT_ACCENT, type=str))
        self._accent = self._valid_color(stored)
        self._production = False
        self._temporary = False
        self._store: PreferencesService | None = None
        self._provider_notice_accepted = False

    def configure_persistence(self, preferences: Preferences, *, readable: bool) -> None:
        """Use the fixed snapshot when present and retain the legacy color for first run."""
        self._production = True
        if not readable:
            self._store = None
            self._apply_accent(QColor(DEFAULT_ACCENT))
        elif "schema_version" in preferences.model_fields_set:
            self._store = PreferencesService()
            self._apply_accent(QColor(preferences.accent))

    @property
    def accent(self) -> QColor:
        return QColor(self._accent)

    @property
    def provider_notice_accepted(self) -> bool:
        return self._provider_notice_accepted

    def accept_provider_notice(self) -> None:
        self._provider_notice_accepted = True

    def use_temporary_accent(self) -> None:
        """Keep preview experiments out of the desktop's saved preferences."""
        self._temporary = True
        self._apply_accent(QColor(DEFAULT_ACCENT))

    def set_accent(self, color: QColor | str) -> None:
        candidate = self._valid_color(color)
        if candidate == self._accent:
            return
        if self._temporary:
            self._apply_accent(candidate)
            return
        if self._store is not None:
            try:
                self._store.update(accent=candidate.name())
            except (OSError, ValueError, LeaseBusy):
                self.saveFailed.emit("No se pudo guardar el color en los ajustes de Here.")
                return
        elif not self._production:
            self._settings.setValue("visual/accent", candidate.name())
        else:
            self.saveFailed.emit("Los ajustes de Here no están disponibles para guardar el color.")
            return
        self._apply_accent(candidate)

    def _apply_accent(self, candidate: QColor) -> None:
        if candidate == self._accent:
            return
        self._accent = candidate
        self.accentChanged.emit(QColor(candidate))

    @staticmethod
    def _valid_color(color: QColor | str) -> QColor:
        candidate = QColor(color)
        if not candidate.isValid():
            return QColor(DEFAULT_ACCENT)
        return candidate
