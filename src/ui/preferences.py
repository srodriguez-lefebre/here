"""Presentation preferences that are independent from recording state."""

from __future__ import annotations

from here.config.preferences import (
    DEFAULT_INDICATOR_TRANSPARENCY,
    MAX_INDICATOR_TRANSPARENCY,
    Preferences,
    PreferencesService,
)
from here.output.ownership import LeaseBusy
from PySide6.QtCore import QObject, QSettings, Signal
from PySide6.QtGui import QColor

DEFAULT_ACCENT = "#8967ff"


class VisualPreferences(QObject):
    indicatorChanged = Signal()
    saveFailed = Signal(str)

    def __init__(self, settings: QSettings | None = None) -> None:
        super().__init__()
        self._settings = settings or QSettings("here", "here")
        stored = str(self._settings.value("visual/accent", DEFAULT_ACCENT, type=str))
        self._accent = self._valid_color(stored)
        self._transparency = DEFAULT_INDICATOR_TRANSPARENCY
        self._production = False
        self._temporary = False
        self._store: PreferencesService | None = None
        self._provider_notice_accepted = False

    def configure_persistence(self, preferences: Preferences, *, readable: bool) -> None:
        """Use the fixed snapshot when present and retain the legacy color for first run."""
        self._production = True
        self._store = None
        if not readable:
            self._apply_indicator(QColor(DEFAULT_ACCENT), DEFAULT_INDICATOR_TRANSPARENCY)
        elif "schema_version" in preferences.model_fields_set:
            self._store = PreferencesService()
            self._apply_indicator(QColor(preferences.accent), preferences.indicator_transparency)

    @property
    def accent(self) -> QColor:
        return QColor(self._accent)

    @property
    def transparency(self) -> int:
        return self._transparency

    @property
    def provider_notice_accepted(self) -> bool:
        return self._provider_notice_accepted

    def accept_provider_notice(self) -> None:
        self._provider_notice_accepted = True

    def use_temporary_indicator(self) -> None:
        """Keep preview experiments out of the desktop's saved preferences."""
        self._temporary = True
        self._apply_indicator(QColor(DEFAULT_ACCENT), DEFAULT_INDICATOR_TRANSPARENCY)

    def set_accent(self, color: QColor | str) -> None:
        self.set_indicator(color, self._transparency)

    def set_indicator(self, color: QColor | str, transparency: int) -> bool:
        """Publish the complete appearance only after the preferences write succeeds."""
        if type(transparency) is not int or not 0 <= transparency <= MAX_INDICATOR_TRANSPARENCY:
            raise ValueError("Invalid indicator transparency")
        candidate = self._valid_color(color)
        if (candidate, transparency) == (self._accent, self._transparency):
            return True
        if self._temporary:
            self._apply_indicator(candidate, transparency)
            return True
        if self._store is not None:
            try:
                self._store.update(accent=candidate.name(), indicator_transparency=transparency)
            except (OSError, ValueError, LeaseBusy):
                self.saveFailed.emit("No se pudo guardar el aspecto del indicador.")
                return False
        elif not self._production:
            self._settings.setValue("visual/accent", candidate.name())
        else:
            self.saveFailed.emit("Los ajustes de Here no están disponibles.")
            return False
        self._apply_indicator(candidate, transparency)
        return True

    def _apply_indicator(self, candidate: QColor, transparency: int) -> None:
        if (candidate, transparency) == (self._accent, self._transparency):
            return
        self._accent = candidate
        self._transparency = transparency
        self.indicatorChanged.emit()

    @staticmethod
    def _valid_color(color: QColor | str) -> QColor:
        candidate = QColor(color)
        if not candidate.isValid():
            return QColor(DEFAULT_ACCENT)
        candidate.setAlpha(255)
        return candidate
